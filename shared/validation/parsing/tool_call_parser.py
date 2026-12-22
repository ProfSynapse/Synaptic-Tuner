"""
Parser for native tool call formats (Mistral, Qwen, Gemma).

Converts text-based tool calls to OpenAI-compatible structured format. The
Qwen3.5 reader, ``parse_native_tool_calls``, needs the tools' schemas instead.

A call inside the model's thinking is only a draft and is never returned.

Supported formats:
- Mistral: [TOOL_CALLS] [{"name": "...", "arguments": {...}}]
- Qwen: <tool_call>{"name": "...", "arguments": {...}}</tool_call>
- Gemma: <|tool_call>call:function_name{"arg":"val"}<tool_call|>
"""
from __future__ import annotations

import json
import math
import re
from typing import Any, Dict, List, Mapping, Optional, Set, Tuple

from .utilities import fix_json_newlines, json_end, split_thinking


def parse_mistral_tool_calls(content: str) -> Optional[List[Dict[str, Any]]]:
    """
    Parse Mistral's [TOOL_CALLS] format and convert to OpenAI tool_calls format.

    Mistral format (in content string):
        [TOOL_CALLS] [{"name": "tool_name", "arguments": "{...}", "id": "123"}]

    OpenAI format (structured):
        [{"id": "123", "type": "function", "function": {"name": "tool_name", "arguments": "{...}"}}]

    Args:
        content: The content string from the model response

    Returns:
        List of OpenAI-format tool calls, or None if no [TOOL_CALLS] found
    """
    content = split_thinking(content).callable_text
    if "[TOOL_CALLS]" not in content:
        return None

    # Extract the JSON array after [TOOL_CALLS]
    # Pattern matches [TOOL_CALLS] followed by a JSON array
    match = re.search(r'\[TOOL_CALLS\]\s*(\[[\s\S]*\])', content)
    if not match:
        return None

    try:
        tool_calls_json = json.loads(match.group(1))
    except json.JSONDecodeError:
        # Try to extract just the first complete JSON array
        # Sometimes there's trailing text after the array
        json_str = match.group(1)
        bracket_count = 0
        end_idx = 0
        for i, char in enumerate(json_str):
            if char == '[':
                bracket_count += 1
            elif char == ']':
                bracket_count -= 1
                if bracket_count == 0:
                    end_idx = i + 1
                    break

        if end_idx > 0:
            try:
                tool_calls_json = json.loads(json_str[:end_idx])
            except json.JSONDecodeError:
                return None
        else:
            return None

    if not isinstance(tool_calls_json, list):
        return None

    # Convert to OpenAI format
    openai_tool_calls = []
    for i, tc in enumerate(tool_calls_json):
        if not isinstance(tc, dict):
            continue

        name = tc.get("name", "")
        arguments = tc.get("arguments", "{}")
        call_id = tc.get("id", f"call_{i}")

        # Ensure arguments is a string (OpenAI format requirement)
        if isinstance(arguments, dict):
            arguments = json.dumps(arguments)
        elif not isinstance(arguments, str):
            arguments = str(arguments)

        openai_tool_calls.append({
            "id": str(call_id),
            "type": "function",
            "function": {
                "name": name,
                "arguments": arguments
            }
        })

    return openai_tool_calls if openai_tool_calls else None


def convert_to_openai_message(content: str) -> Dict[str, Any]:
    """
    Convert a Mistral response to OpenAI message format.

    If [TOOL_CALLS] is present, returns dict with tool_calls.
    Otherwise returns dict with content.

    Args:
        content: The content string from the model response

    Returns:
        OpenAI-format message dict
    """
    tool_calls = parse_mistral_tool_calls(content)

    if tool_calls:
        return {
            "role": "assistant",
            "content": None,
            "tool_calls": tool_calls
        }
    else:
        return {
            "role": "assistant",
            "content": content
        }


def extract_tool_info(content: str) -> List[Tuple[str, Dict[str, Any]]]:
    """
    Extract tool names and parsed arguments from Mistral format.

    Useful for validation - returns (name, parsed_arguments) tuples.

    Args:
        content: The content string containing [TOOL_CALLS]

    Returns:
        List of (tool_name, arguments_dict) tuples
    """
    tool_calls = parse_mistral_tool_calls(content)
    if not tool_calls:
        return []

    result = []
    for tc in tool_calls:
        name = tc["function"]["name"]
        args_str = tc["function"]["arguments"]
        try:
            args = json.loads(args_str) if args_str else {}
        except json.JSONDecodeError:
            args = {}
        result.append((name, args))

    return result


def is_mistral_tool_call(content: str) -> bool:
    """Check if content contains Mistral-format tool calls."""
    return bool(content and "[TOOL_CALLS]" in content)


# ---------------------------------------------------------------------------
# Qwen Format Parsing
# ---------------------------------------------------------------------------

def parse_qwen_tool_calls(content: str) -> Optional[List[Dict[str, Any]]]:
    """
    Parse Qwen's <tool_call> format and convert to OpenAI tool_calls format.

    For scoring and display only. Broken calls are read as well as possible,
    so the result must never be run. ``parse_response`` is strict.

    Qwen format (in content string):
        <tool_call>
        {"name": "tool_name", "arguments": {...}}
        </tool_call>

    OpenAI format (structured):
        [{"id": "call_0", "type": "function", "function": {"name": "tool_name", "arguments": "{...}"}}]

    Args:
        content: The content string from the model response

    Returns:
        List of OpenAI-format tool calls, or None if no <tool_call> found
    """
    content = split_thinking(content).callable_text
    if "<tool_call>" not in content:
        return None

    # Find all <tool_call>...</tool_call> blocks
    tool_call_pattern = re.compile(
        r'<tool_call>\s*([\s\S]*?)\s*</tool_call>',
        re.IGNORECASE
    )

    openai_tool_calls = []

    # Complete calls read the same way everywhere, also when an argument holds
    # ``</tool_call>``. Only broken ones need the best effort below.
    try:
        return [
            {"id": f"call_{i}", "type": "function", "function": {"name": name, "arguments": json.dumps(arguments)}}
            for i, (name, arguments, _) in enumerate(parse_json_tool_calls(content))
        ]
    except UnreadableToolCall:
        pass

    for i, match in enumerate(tool_call_pattern.finditer(content)):
        json_content = match.group(1).strip()
        tool_obj = None

        # Try to parse JSON, with fallback for malformed output
        try:
            tool_obj = json.loads(json_content)
        except json.JSONDecodeError as e:
            # If it's a control character error, try fixing newlines
            if "control character" in str(e).lower():
                try:
                    fixed_json = fix_json_newlines(json_content)
                    tool_obj = json.loads(fixed_json)
                except json.JSONDecodeError:
                    pass

        if not tool_obj:
            # Fallback: Try to extract name and arguments separately from
            # partially malformed JSON. Keep this best-effort and generic.
            name = _extract_string_field(json_content, "name")
            args_str = _extract_object_field(json_content, "arguments")

            if name:
                arguments = "{}"
                if args_str:
                    try:
                        args_obj = json.loads(args_str)
                        arguments = json.dumps(args_obj)
                    except json.JSONDecodeError:
                        try:
                            fixed_args = fix_json_newlines(args_str)
                            args_obj = json.loads(fixed_args)
                            arguments = json.dumps(args_obj)
                        except json.JSONDecodeError:
                            arguments = args_str

                openai_tool_calls.append({
                    "id": f"call_{i}",
                    "type": "function",
                    "recovered": True,
                    "function": {
                        "name": name,
                        "arguments": arguments
                    }
                })
            continue

        if not isinstance(tool_obj, dict):
            continue

        name = tool_obj.get("name", "")
        arguments = tool_obj.get("arguments", {})

        # Ensure arguments is a string (OpenAI format requirement)
        if isinstance(arguments, dict):
            arguments = json.dumps(arguments)
        elif not isinstance(arguments, str):
            arguments = str(arguments)

        openai_tool_calls.append({
            "id": f"call_{i}",
            "type": "function",
            "function": {
                "name": name,
                "arguments": arguments
            }
        })

    return openai_tool_calls if openai_tool_calls else None


def _extract_string_field(content: str, field_name: str) -> Optional[str]:
    pattern = re.compile(
        rf'["\']{re.escape(field_name)}["\']\s*:\s*["\']([^"\']+)["\']',
        re.IGNORECASE,
    )
    match = pattern.search(content or "")
    if not match:
        return None
    return match.group(1).strip() or None


def _extract_object_field(content: str, field_name: str) -> Optional[str]:
    key_match = re.search(
        rf'["\']{re.escape(field_name)}["\']\s*:\s*',
        content or "",
        re.IGNORECASE,
    )
    if not key_match:
        return None

    start = (content or "").find("{", key_match.end())
    if start == -1:
        return None

    depth = 0
    in_string = False
    escape = False
    quote_char = ""
    for index in range(start, len(content)):
        char = content[index]
        if in_string:
            if escape:
                escape = False
            elif char == "\\":
                escape = True
            elif char == quote_char:
                in_string = False
            continue

        if char in {'"', "'"}:
            in_string = True
            quote_char = char
            continue
        if char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return content[start:index + 1]

    return None


def is_qwen_tool_call(content: str) -> bool:
    """Check if content contains Qwen-format tool calls."""
    return bool(content and "<tool_call>" in content)


# ---------------------------------------------------------------------------
# Strict reading, for calls that will be run
# ---------------------------------------------------------------------------

# Where a JSON call starts. ``tool_call:`` in the middle of a sentence is only
# a mention, unless arguments follow it.
_JSON_CALL_MARKER = re.compile(
    r"(?P<qwen><tool_call>)|(?P<stray></tool_call>)|(?P<mistral>\[TOOL_CALLS\])"
    r"|(?P<chatml>^[ \t]*tool_call:)|(?P<inline>tool_call:(?=[ \t]*\S+[ \t]*\n\s*arguments:))",
    re.MULTILINE,
)
_CHATML_HEAD = re.compile(r"[ \t]*(?P<name>[\w.-]+)[ \t]*\r?\n[ \t]*arguments:")
_QWEN_END = re.compile(r"\s*</tool_call>")
_LINE_END = re.compile(r"[ \t]*(?:\r?\n|\Z)")
_CALL_KEYS = frozenset({"name", "arguments", "id", "type"})


class UnreadableToolCall(ValueError):
    """A tool call that can't be read without guessing. The message says why."""


def json_call_start(content: str) -> Optional[int]:
    """Where the first JSON call in the text starts, readable or not."""
    marker = _JSON_CALL_MARKER.search(content)
    return None if marker is None else marker.start()


def parse_json_tool_calls(content: str) -> List[Tuple[str, Dict[str, Any], str]]:
    """Read every JSON call in the text as ``(name, arguments, raw)``.

    Knows ``<tool_call>{...}</tool_call>``, ``[TOOL_CALLS] [{...}]`` and
    ``tool_call: NAME`` followed by ``arguments: {...}``. Broken JSON is never
    repaired, and it is all or nothing: after one broken call, nobody can say
    where the next one starts.

    Raises:
        UnreadableToolCall: If any call is incomplete or malformed.
    """
    calls: List[Tuple[str, Dict[str, Any], str]] = []
    position = 0
    while marker := _JSON_CALL_MARKER.search(content, position):
        kind, start = marker.lastgroup, marker.end()
        if kind == "stray":
            raise UnreadableToolCall("the tag </tool_call> stands outside a tool call")
        if kind == "inline":
            raise UnreadableToolCall("a tool call must start on its own line")
        if kind == "chatml":
            head = _CHATML_HEAD.match(content, start)
            if head is None:
                raise UnreadableToolCall("a tool call needs a name and a line with its arguments")
            arguments, position = _json_after(content, head.end(), f"the call to '{head['name']}'")
            if not _LINE_END.match(content, position):
                raise UnreadableToolCall(f"text follows the arguments of '{head['name']}'")
            calls.append((*_checked_call({"name": head["name"], "arguments": arguments}), content[marker.start():position]))
            continue
        value, position = _json_after(content, start, "a tool call")
        if kind == "qwen":
            end = _QWEN_END.match(content, position)
            if end is None:
                raise UnreadableToolCall("a tool call is malformed: expected </tool_call>")
            position = end.end()
            calls.append((*_checked_call(value), content[start:end.start()].strip()))
            continue
        if not isinstance(value, list) or not value:
            raise UnreadableToolCall("[TOOL_CALLS] must be followed by a JSON list of calls")
        calls.extend((*_checked_call(item), json.dumps(item, ensure_ascii=False)) for item in value)
    return calls


def read_json_arguments(arguments: Any) -> Dict[str, Any]:
    """The arguments of a call as an object. A string must be the JSON of one."""
    if isinstance(arguments, str):
        try:
            arguments = _STRICT_JSON.decode(arguments)
        except (ValueError, RecursionError):
            raise UnreadableToolCall("its arguments are not valid JSON") from None
    if not isinstance(arguments, dict):
        raise UnreadableToolCall("its arguments are not a JSON object")
    return arguments


def _json_after(content: str, position: int, where: str) -> Tuple[Any, int]:
    while position < len(content) and content[position].isspace():
        position += 1
    try:
        return _STRICT_JSON.raw_decode(content, position)
    except (ValueError, RecursionError):
        raise UnreadableToolCall(f"{where} is not valid JSON") from None


def _checked_call(value: Any) -> Tuple[str, Dict[str, Any]]:
    if not isinstance(value, dict) or not isinstance(value.get("name"), str) or not value["name"].strip():
        raise UnreadableToolCall("a tool call has no name")
    name = value["name"].strip()
    if "arguments" not in value or not _CALL_KEYS.issuperset(value):
        raise UnreadableToolCall(f"the call to '{name}' must have exactly a name and arguments")
    try:
        return name, read_json_arguments(value["arguments"])
    except UnreadableToolCall as problem:
        raise UnreadableToolCall(f"the call to '{name}' is unclear: {problem}") from None


def _no_duplicates(pairs: List[Tuple[str, Any]]) -> Dict[str, Any]:
    if len({key for key, _ in pairs}) != len(pairs):
        raise ValueError("duplicate key")
    return dict(pairs)


def _finite(text: str) -> float:
    value = float(text)
    if not math.isfinite(value):
        raise ValueError("not a finite number")
    return value


# A raw line break in a string is clear, so it is allowed.
_STRICT_JSON = json.JSONDecoder(
    object_pairs_hook=_no_duplicates, parse_float=_finite, parse_constant=_finite, strict=False
)


# ---------------------------------------------------------------------------
# Qwen3.5 / Qwen3-Coder Native Format Parsing
# ---------------------------------------------------------------------------
# The chat template writes a call as tags around raw text:
#
#     <tool_call>
#     <function=NAME>
#     <parameter=ARGUMENT>
#     VALUE
#     </parameter>
#     </function>
#     </tool_call>
#
# Objects and lists are JSON, everything else is plain text (booleans as
# ``True``/``False``). Nothing is escaped, so text that contains one of these
# tags can't be told from the call's own structure, and only the tool's schema
# says whether ``5`` is a number or text. Servers guess in such cases. This
# reader refuses, because the call would be run.

_NATIVE_TAG = re.compile(r"<\s*/?\s*(?:tool_call|function|parameter)\s*(?:=[^<>]*)?>", re.IGNORECASE)
_NATIVE_START = re.compile(r"\s*<function=")
_NATIVE_WITHOUT_WRAPPER = re.compile(r"^[ \t]*<function=[^<>\n]+>", re.MULTILINE)
_JSON_NUMBER = re.compile(r"-?(?:0|[1-9][0-9]*)(?P<fraction>\.[0-9]+)?(?P<exponent>[eE][+-]?[0-9]+)?")
_JSON_TYPES = frozenset({"string", "integer", "number", "boolean", "null", "object", "array"})
_PLAIN_WORDS = {"true": "boolean", "false": "boolean", "null": "null", "none": "null"}


def has_native_tool_call(content: str) -> bool:
    """Whether the text calls a tool in the ``<function=NAME>`` format, readable or not."""
    if "<tool_call>" not in content:
        return _NATIVE_WITHOUT_WRAPPER.search(content) is not None
    position = 0
    while (start := content.find("<tool_call>", position)) != -1:
        position = start + len("<tool_call>")
        if _NATIVE_START.match(content, position):
            return True
        # The text inside a JSON call is data.
        position = json_end(content, position) or position
    return False


def parse_native_tool_calls(
    content: str, tool_schemas: Mapping[str, Mapping[str, Any]], *, cut_off: bool = False
) -> List[Tuple[str, Dict[str, Any], str]]:
    """Read every native call as ``(name, arguments, raw)``, typed by the tools' schemas.

    ``tool_schemas`` maps each tool name to the JSON Schema of its arguments.
    It is all or nothing: one unclear call may have swallowed or produced the
    next one, so then none is returned. Text after a call is refused too. The
    model is told to write none, so it may be the rest of a value that held the
    closing tags. ``cut_off`` says that the model was stopped before it was done.

    Raises:
        UnreadableToolCall: If any call, or any tag around the calls, is unclear.
    """
    if cut_off:
        raise UnreadableToolCall("the reply was cut off, so its last value may be too")
    calls: List[Tuple[str, Dict[str, Any], str]] = []
    tags = [(match.group(0), match.start(), match.end()) for match in _NATIVE_TAG.finditer(content)]
    index = 0

    def expect(wanted: str, where: str, after: int) -> Tuple[str, int]:
        """The next tag, which must follow directly: its value and its end."""
        nonlocal index
        tag, start, end = tags[index] if index < len(tags) else ("", len(content), len(content))
        if not tag:
            raise UnreadableToolCall(f"{where} is cut off: {wanted} is missing")
        value = tag[len(wanted):-1] if wanted.endswith("=") else ""
        if (tag != wanted if not wanted.endswith("=") else not tag.startswith(wanted)) or content[after:start].strip():
            raise UnreadableToolCall(f"{where} is malformed: expected {wanted}")
        index += 1
        return value, end

    while index < len(tags):
        begin = tags[index][1]
        if tags[index][0] != "<tool_call>":
            raise UnreadableToolCall(f"the tag {tags[index][0]} stands outside a tool call")
        index += 1
        name, position = expect("<function=", "a tool call", tags[index - 1][2])
        if name not in tool_schemas:
            raise UnreadableToolCall(f"there is no tool named '{name}' with a known schema")
        schema, where = tool_schemas[name], f"the call to '{name}'"
        arguments: Dict[str, Any] = {}
        while index < len(tags) and tags[index][0].startswith("<parameter="):
            argument, value_start = expect("<parameter=", where, position)
            if argument in arguments:
                raise UnreadableToolCall(f"{where} has the parameter '{argument}' twice")
            # The value may be any text, so only the tag after it is checked.
            tag, value_end, position = tags[index] if index < len(tags) else ("", 0, 0)
            if tag != "</parameter>":
                problem = f"contains the tag {tag}" if tag else "is cut off"
                raise UnreadableToolCall(f"{where} is unclear: the value of '{argument}' {problem}")
            index += 1
            arguments[argument] = _typed_value(
                content[value_start:value_end], _parameter_schema(schema, argument, where), schema,
                f"{where} has an unclear value for '{argument}'",
            )
        _, position = expect("</function>", where, position)
        _, position = expect("</tool_call>", where, position)
        if content[position:tags[index][1] if index < len(tags) else None].strip():
            raise UnreadableToolCall(f"text follows {where}")
        calls.append((name, arguments, content[begin:position]))
    return calls


def _parameter_schema(schema: Mapping[str, Any], argument: str, where: str) -> Any:
    properties = schema.get("properties")
    if isinstance(properties, Mapping) and argument in properties:
        return properties[argument]
    extra = schema.get("additionalProperties")
    if isinstance(extra, Mapping):
        return extra
    raise UnreadableToolCall(f"{where} has the unknown parameter '{argument}'")


def _typed_value(text: str, schema: Any, root: Mapping[str, Any], problem: str) -> Any:
    """The one value the text stands for under its schema."""
    options = _value_options(schema, root)
    if not options:
        raise UnreadableToolCall(f"{problem}: its schema names no type")
    kinds = {kind for kind, _ in options}
    plain = text.strip()
    found: List[Tuple[str, Any]] = []
    for kind in sorted(kinds - {"string"}):
        value, ok = _read_as(kind, plain, problem)
        if ok and (value, type(value)) not in [(other, type(other)) for _, other in found]:
            found.append((kind, value))
    if "string" not in kinds:
        if len(found) != 1:
            raise UnreadableToolCall(f"{problem}: expected {' or '.join(sorted(kinds))}")
        return found[0][1]

    string = _framed_text(text, problem)
    if not found and not _looks_like(plain, kinds):
        return string
    # Text and another type both fit, or nearly. Only a fixed list of values can decide.
    allowed = [
        value
        for kind, value in [("string", string), *found]
        if any(kind == option and (bool(found) if values is None else value in values) for option, values in options)
    ]
    if len(allowed) != 1:
        raise UnreadableToolCall(f"{problem}: it could be text or {' or '.join(sorted(kinds - {'string'}))}")
    return allowed[0]


def _framed_text(text: str, problem: str) -> str:
    """The text without the one line break the template writes on each side."""
    if text in ("", "\n"):
        return ""
    if text.startswith("\n") and text.endswith("\n"):
        return text[1:-1]
    if text.startswith("\n") or text.endswith("\n"):
        raise UnreadableToolCall(f"{problem}: a line break is missing before or after it")
    return text


def _read_as(kind: str, plain: str, problem: str) -> Tuple[Any, bool]:
    """The text as a value of this type, and whether it is one."""
    if kind in ("boolean", "null"):
        # The template writes Python's words, JSON has its own.
        words = {"true": True, "True": True, "false": False, "False": False} if kind == "boolean" else {"null": None, "None": None}
        return (words[plain], True) if plain in words else (None, False)
    if kind in ("integer", "number"):
        number = _JSON_NUMBER.fullmatch(plain)
        if number is None or (kind == "integer" and (number["fraction"] or number["exponent"])):
            return None, False
    elif plain[:1] != {"object": "{", "array": "["}[kind]:
        return None, False
    try:
        return _STRICT_JSON.decode(plain), True
    except (ValueError, RecursionError):
        return None, False


def _looks_like(plain: str, kinds: Set[str]) -> bool:
    """Whether text was probably meant as one of the other types, but isn't quite."""
    if _PLAIN_WORDS.get(plain.lower()) in kinds:
        return True
    if ("object" in kinds and plain.startswith("{")) or ("array" in kinds and plain.startswith("[")):
        return True
    if kinds & {"integer", "number"}:
        try:
            float(plain)
            return True
        except ValueError:
            pass
    return False


def _value_options(schema: Any, root: Mapping[str, Any], depth: int = 0) -> List[Tuple[str, Optional[List[Any]]]]:
    """Every ``(type, allowed values or None)`` a schema permits; empty when it doesn't say."""
    if not isinstance(schema, Mapping) or depth > 16:
        return []
    reference = schema.get("$ref")
    if reference is not None:
        return _value_options(_resolve(reference, root), root, depth + 1)
    values = [schema["const"]] if "const" in schema else schema.get("enum")
    values = list(values) if isinstance(values, (list, tuple)) else None
    declared = schema.get("type")
    if declared is not None:
        kinds = [declared] if isinstance(declared, str) else list(declared)
        return [(kind, values) for kind in kinds] if _JSON_TYPES.issuperset(kinds) else []
    if values is not None:
        return [(kind, values) for kind in dict.fromkeys(_type_of(value) for value in values)]
    for key in ("anyOf", "oneOf", "allOf"):
        if key in schema and (key != "allOf" or len(schema[key]) == 1):
            branches = [_value_options(branch, root, depth + 1) for branch in schema[key]]
            # One branch without a type makes the whole choice unclear.
            return [option for branch in branches for option in branch] if all(branches) else []
    return []


def _resolve(reference: Any, root: Mapping[str, Any]) -> Any:
    if not isinstance(reference, str) or not reference.startswith("#/"):
        return None
    node: Any = root
    for part in reference[2:].split("/"):
        node = node.get(part.replace("~1", "/").replace("~0", "~")) if isinstance(node, Mapping) else None
    return node


def _type_of(value: Any) -> str:
    if value is None:
        return "null"
    for kind, types in (("boolean", bool), ("integer", int), ("number", float), ("string", str), ("array", list)):
        if isinstance(value, types):
            return kind
    return "object"


# ---------------------------------------------------------------------------
# Gemma Format Parsing
# ---------------------------------------------------------------------------

# Outer pattern: iterate over each <|tool_call>...<tool_call|> block
# Closing tag is optional to handle truncated model output
_GEMMA_TOOL_CALL_ITER = re.compile(
    r'<\|tool_call>(.*?)(?:<tool_call\|>|$)',
    re.DOTALL,
)

# Inner pattern: extract function name and JSON arguments from block content
# Allow optional whitespace between name and opening brace (model sometimes adds newlines)
_GEMMA_TOOL_CALL_ENTRY = re.compile(
    r'call\:(?P<name>[\w]+)\s*(?P<arguments>\{.*\})',
    re.DOTALL,
)


def parse_gemma_tool_calls(content: str) -> Optional[List[Dict[str, Any]]]:
    """
    Parse Gemma's <|tool_call>call:name{...}<tool_call|> format to OpenAI tool_calls.

    Gemma format (in content string):
        <|tool_call>call:function_name{"arg":"val"}<tool_call|>

    OpenAI format (structured):
        [{"id": "call_0", "type": "function", "function": {"name": "...", "arguments": "{...}"}}]

    Args:
        content: The content string from the model response

    Returns:
        List of OpenAI-format tool calls, or None if no Gemma tool calls found
    """
    content = split_thinking(content).callable_text
    if "<|tool_call>" not in content:
        return None

    openai_tool_calls = []

    for i, block_match in enumerate(_GEMMA_TOOL_CALL_ITER.finditer(content)):
        block_body = block_match.group(1).strip()
        entry_match = _GEMMA_TOOL_CALL_ENTRY.search(block_body)
        if not entry_match:
            continue

        name = entry_match.group("name")
        args_raw = entry_match.group("arguments")

        # Gemma uses <|"|> as escaped quotes in arguments; replace before parsing
        args_cleaned = args_raw.replace('<|"|>', '"')

        # Validate that arguments is parseable JSON; keep as string either way
        try:
            args_obj = json.loads(args_cleaned)
            arguments = json.dumps(args_obj)
        except json.JSONDecodeError:
            # Gemma may output unquoted keys like {name:"val"} — quote them
            args_fixed = re.sub(
                r'(?<=[{,])\s*(\w+)\s*:',
                r'"\1":',
                args_cleaned,
            )
            try:
                args_obj = json.loads(args_fixed)
                arguments = json.dumps(args_obj)
            except json.JSONDecodeError:
                arguments = args_cleaned

        openai_tool_calls.append({
            "id": f"call_{i}",
            "type": "function",
            "function": {
                "name": name,
                "arguments": arguments,
            },
        })

    return openai_tool_calls if openai_tool_calls else None


def is_gemma_tool_call(content: str) -> bool:
    """Check if content contains Gemma-format tool calls."""
    return bool(content and "<|tool_call>" in content)


# ---------------------------------------------------------------------------
# Unified Parsing
# ---------------------------------------------------------------------------

def parse_tool_calls(content: str) -> Optional[List[Dict[str, Any]]]:
    """
    Parse tool calls from any supported format.

    Tries Gemma first (most specific markers), then Qwen, then Mistral.

    Args:
        content: The content string from the model response

    Returns:
        List of OpenAI-format tool calls, or None if no tool calls found
    """
    if not content:
        return None

    # Try Gemma format first (<|tool_call>call:name{...}<tool_call|>)
    if is_gemma_tool_call(content):
        return parse_gemma_tool_calls(content)

    # Try Qwen format (<tool_call>...</tool_call>)
    if is_qwen_tool_call(content):
        return parse_qwen_tool_calls(content)

    # Try Mistral format ([TOOL_CALLS] [...])
    if is_mistral_tool_call(content):
        return parse_mistral_tool_calls(content)

    return None


def has_tool_call(content: str) -> bool:
    """Check if content contains any supported tool call format."""
    return (
        is_gemma_tool_call(content)
        or is_qwen_tool_call(content)
        or is_mistral_tool_call(content)
    )
