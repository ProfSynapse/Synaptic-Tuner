"""SynthChat Parsing - Response parsing and environment normalization.

Location: SynthChat/parsing.py
Purpose: Parse LLM-generated assistant responses (tool calls, thinking blocks,
         direct JSON) and normalize generated environment payloads for
         downstream validation.
Usage: Called by SynthChatGenerator methods in generator.py during the
       assistant response and environment generation stages.
"""

import json
import re
from copy import deepcopy
from typing import Any, Dict, List, Optional

from shared.validation.parsing.configured_formats import (
    extract_lenient_wrapper_arguments,
    match_configured_wrapper,
    sanitize_wrapper_string_fields,
)
from shared.validation.parsing.tool_call_parser import UnreadableToolCall, read_json_arguments


def _repair_truncated_json(json_str: str) -> str:
    """Best-effort repair for under-closed JSON emitted by the model."""
    result = []
    stack = []
    in_string = False
    escape_next = False

    for char in json_str:
        result.append(char)

        if escape_next:
            escape_next = False
            continue

        if char == "\\":
            escape_next = True
            continue

        if char == '"':
            in_string = not in_string
            continue

        if in_string:
            continue

        if char == "{":
            stack.append("}")
        elif char == "[":
            stack.append("]")
        elif char in "}]":
            if stack and stack[-1] == char:
                stack.pop()

    if in_string:
        result.append('"')

    while stack:
        result.append(stack.pop())

    return "".join(result)


def _normalize_tool_arguments(args_raw: Any, function_name: Optional[str] = None, *, wrapper_specs=None) -> Any:
    """Unwrap common nested argument wrapper shapes into the actual args object."""
    args = args_raw

    if isinstance(args, str):
        try:
            args = json.loads(args)
        except json.JSONDecodeError:
            lenient = extract_lenient_wrapper_arguments(args, specs=wrapper_specs)
            if lenient:
                return lenient
            try:
                args = json.loads(_repair_truncated_json(args))
            except json.JSONDecodeError:
                return args_raw

    # Some models nest the real args under {"arguments": {...}} or
    # {"function": "...", "arguments": {...}} despite direct-tool instructions.
    for _ in range(3):
        if isinstance(args, dict) and isinstance(args.get("function"), dict):
            args = args["function"].get("arguments", args)
            continue
        if isinstance(args, dict) and isinstance(args.get("tool_calls"), list) and args["tool_calls"]:
            first = args["tool_calls"][0]
            if isinstance(first, dict):
                fn = first.get("function")
                if isinstance(fn, dict):
                    args = fn.get("arguments", args)
                    continue
        if isinstance(args, dict) and "arguments" in args:
            inner = args.get("arguments")
            if isinstance(inner, str):
                try:
                    args = json.loads(inner)
                    continue
                except json.JSONDecodeError:
                    try:
                        args = json.loads(_repair_truncated_json(inner))
                        continue
                    except json.JSONDecodeError:
                        break
            if isinstance(inner, dict):
                args = inner
                continue
        break

    if isinstance(args, dict):
        args = sanitize_wrapper_string_fields(args, function_name=function_name, specs=wrapper_specs)

    return args


def _arguments_as_written(args_raw: Any, function_name: str, *, wrapper_specs=None) -> Any:
    """The arguments of a call that will run: exactly the object the model wrote.

    What can't be read without guessing is returned unchanged, so the
    environment refuses it and tells the model why.
    """
    try:
        args = read_json_arguments(args_raw)
    except UnreadableToolCall:
        return args_raw
    return sanitize_wrapper_string_fields(args, function_name=function_name, specs=wrapper_specs)


def _order_wrapper_arguments(args: Dict[str, Any], wrapper_spec: Dict[str, Any]) -> Dict[str, Any]:
    """Serialize wrapper arguments in the format's declared field order, extras last.

    Models emit keys in arbitrary order; a canonical order keeps training rows
    and preference pairs from differing in key order alone.
    """
    declared = [name for name in wrapper_spec.get("field_names") or [] if name in args]
    extras = [name for name in args if name not in declared]
    return {name: args[name] for name in declared + extras}


def _omit_optional_wrapper_nulls(args: Dict[str, Any], spec: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Remove structured-output placeholders only for explicit non-null optional fields."""
    if spec is None or spec.get("arguments_encoding") != "object":
        return args
    properties = spec.get("properties") or {}
    required = spec.get("required_fields") or []
    result = dict(args)
    for name, value in args.items():
        schema = properties.get(name)
        if value is not None or name in required or not isinstance(schema, dict):
            continue
        # Complex schemas may admit null through branches or references. Preserve
        # their value and leave interpretation to the existing schema validator.
        if set(schema) - {"type", "description", "title", "default", "examples", "minLength", "maxLength", "pattern", "minimum", "maximum", "enum", "const"}:
            continue
        kind = schema.get("type")
        excludes_null = (
            isinstance(kind, str) and kind in {"string", "number", "integer", "boolean", "array", "object"}
        ) or (
            isinstance(kind, list) and bool(kind)
            and all(item in {"string", "number", "integer", "boolean", "array", "object"} for item in kind if isinstance(item, str))
            and all(isinstance(item, str) for item in kind)
        )
        if excludes_null:
            result.pop(name)
    return result


def stringify_assistant_message(response: Any) -> str:
    """Convert an assistant response dict to a plain text summary."""
    if isinstance(response, str):
        return response
    if isinstance(response, dict):
        content = response.get("content")
        tool_calls = response.get("tool_calls") or []
        parts: List[str] = []
        if isinstance(content, str) and content.strip():
            parts.append(content.strip())
        if tool_calls:
            parts.append(f"Tool calls: {tool_calls}")
        return "\n\n".join(parts).strip() or json.dumps(response)
    return str(response)


def parse_assistant_response(content: str, scenario: Dict, *, wrapper_specs=None, will_run: bool = False) -> Dict:
    """Parse assistant response for tool calls and thinking.

    Handles four cases:
    1. Direct JSON: response is already {"content":..., "tool_calls":[...]}
    2. Text-only: content is text, no tool_calls
    3. Tool-only: content is null or empty, tool_calls present
    4. Thinking+tool: content contains <thinking>...</thinking>, tool_calls present

    With ``will_run`` the calls go to an environment. Then only complete JSON
    counts: nothing is repaired or unwrapped, a key written twice is refused,
    and no call is taken from prose or from the scenario.

    Returns:
        Assistant message dict with role, content, and optional tool_calls
    """
    wrapper_specs = None if wrapper_specs is None else tuple(deepcopy(tuple(wrapper_specs)))
    if content is None:
        content = ""

    content_stripped = content.strip()

    # Strip markdown code fences if present
    if content_stripped.startswith('```'):
        first_newline = content_stripped.find('\n')
        if first_newline > 0:
            content_stripped = content_stripped[first_newline + 1:]
        if content_stripped.rstrip().endswith('```'):
            content_stripped = content_stripped.rstrip()[:-3].strip()

    if content_stripped.startswith('{') and '"tool_calls"' in content_stripped:
        if will_run:
            parsed = _whole_json_object(content_stripped)
        else:
            try:
                parsed = json.loads(content_stripped)
            except json.JSONDecodeError:
                fixed = content_stripped
                fixed = re.sub(r'\n\s*', ' ', fixed)
                try:
                    parsed = json.loads(fixed)
                except json.JSONDecodeError:
                    parsed = None

        if parsed and "tool_calls" in parsed and isinstance(parsed["tool_calls"], list):
                message = {"role": "assistant"}
                message["content"] = parsed.get("content")

                tool_calls = []
                for tc in parsed["tool_calls"]:
                    normalized_tc = {
                        "id": tc.get("id", f"call_{len(tool_calls)+1:04d}"),
                        "type": tc.get("type", "function"),
                        "function": {}
                    }
                    fn = tc.get("function", {})
                    normalized_tc["function"]["name"] = fn.get("name", "")

                    args = fn.get("arguments", "{}")
                    read_arguments = _arguments_as_written if will_run else _normalize_tool_arguments
                    normalized_args = read_arguments(args, function_name=fn.get("name", ""), wrapper_specs=wrapper_specs)
                    normalized_name = fn.get("name", "")
                    wrapper_spec = match_configured_wrapper(normalized_args, function_name=normalized_name, specs=wrapper_specs)
                    if wrapper_spec is not None:
                        normalized_name = wrapper_spec["wrapper_name"]

                    normalized_tc["function"]["name"] = normalized_name
                    if isinstance(normalized_args, dict):
                        if isinstance(args, dict):
                            normalized_args = _omit_optional_wrapper_nulls(
                                normalized_args,
                                wrapper_spec if fn.get("name") == (wrapper_spec or {}).get("wrapper_name") else None,
                            )
                        if wrapper_spec is not None:
                            normalized_args = _order_wrapper_arguments(normalized_args, wrapper_spec)
                        normalized_tc["function"]["arguments"] = json.dumps(normalized_args)
                    else:
                        normalized_tc["function"]["arguments"] = args

                    tool_calls.append(normalized_tc)

                message["tool_calls"] = tool_calls
                return message
        if parsed and parsed.get("tool_calls") is None and isinstance(parsed.get("content"), str):
            return {
                "role": "assistant",
                "content": parsed.get("content"),
            }

    parsed_object = _whole_json_object(content_stripped) if will_run else parse_json_object(content_stripped)
    wrapper_spec = match_configured_wrapper(parsed_object, specs=wrapper_specs)
    if wrapper_spec is not None:
        return {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_0001",
                    "type": "function",
                    "function": {
                        "name": wrapper_spec["wrapper_name"],
                        "arguments": json.dumps(parsed_object),
                    },
                }
            ],
        }

    if will_run:
        message = {"role": "assistant", "content": content}
        if content_stripped.startswith("{") and '"tool_calls"' in content_stripped:
            # A broken call, not an answer. An empty list fails validation, so
            # the model is asked again.
            message["tool_calls"] = []
        return message

    # Extract thinking block if present
    thinking_match = re.search(r'<thinking>(.*?)</thinking>', content, re.DOTALL)
    thinking_block = None
    if thinking_match:
        thinking_block = f"<thinking>{thinking_match.group(1)}</thinking>"
        content_without_thinking = content.replace(thinking_match.group(0), '').strip()
    else:
        content_without_thinking = content

    # Detect tool calls - look for patterns like:
    # "tool_name(args)" or "Use: tool_name" or JSON-like tool definitions
    tool_calls = []
    tool_pattern = r'(\w+Manager_\w+)\s*\((.*?)\)'
    tool_matches = re.finditer(tool_pattern, content_without_thinking)

    call_id_counter = 1
    for match in tool_matches:
        tool_name = match.group(1)
        tool_args = match.group(2).strip()

        try:
            if not tool_args.startswith('{'):
                tool_args = '{' + tool_args + '}'
            arguments_str = tool_args
        except:
            arguments_str = "{}"

        tool_calls.append({
            "id": f"call_{call_id_counter:04d}",
            "type": "function",
            "function": {
                "name": tool_name,
                "arguments": arguments_str
            }
        })
        call_id_counter += 1

    # If scenario specifies a tool but we didn't detect it, create from scenario
    if not tool_calls and scenario.get("type") == "tool":
        tool_name = scenario.get("tool", "")
        if tool_name:
            json_match = re.search(r'\{[^}]+\}', content_without_thinking)
            arguments_str = json_match.group(0) if json_match else "{}"
            parsed_args = parse_json_object(arguments_str) if arguments_str else None
            wrapper_spec = match_configured_wrapper(parsed_args, function_name=tool_name, specs=wrapper_specs)
            if wrapper_spec is not None:
                tool_name = wrapper_spec["wrapper_name"]
                arguments_str = json.dumps(parsed_args)

            tool_calls.append({
                "id": "call_0001",
                "type": "function",
                "function": {
                    "name": tool_name,
                    "arguments": arguments_str
                }
            })

    # Build final message
    message = {"role": "assistant"}

    if tool_calls:
        message["tool_calls"] = tool_calls
        message["content"] = thinking_block if thinking_block else None
    else:
        message["content"] = content

    return message


def _whole_json_object(text: str) -> Optional[Dict[str, Any]]:
    """The object the whole text stands for, read as strictly as a call's arguments."""
    try:
        return read_json_arguments(text)
    except UnreadableToolCall:
        return None


def parse_json_object(content: str) -> Optional[Dict[str, Any]]:
    """Parse a JSON object from model output, tolerating code fences."""
    candidate = (content or "").strip()
    if not candidate:
        return None

    if candidate.startswith("```"):
        first_newline = candidate.find("\n")
        if first_newline != -1:
            candidate = candidate[first_newline + 1:]
        candidate = candidate.rstrip()
        if candidate.endswith("```"):
            candidate = candidate[:-3].rstrip()

    try:
        parsed = json.loads(candidate)
    except json.JSONDecodeError:
        start = candidate.find("{")
        end = candidate.rfind("}")
        if start == -1 or end == -1 or end <= start:
            return None
        try:
            parsed = json.loads(candidate[start:end + 1])
        except json.JSONDecodeError:
            return None

    return parsed if isinstance(parsed, dict) else None


def _normalize_generated_assertion(assertion: Any) -> Any:
    """Normalize field name aliases in a single assertion dict."""
    if not isinstance(assertion, dict):
        return assertion

    normalized = deepcopy(assertion)
    assertion_type = str(normalized.get("type") or "").strip()

    # Generated environments often use more natural field names than the
    # validator contract. Normalize those aliases here so environment seeds
    # stay strict downstream without having to tutor the model in the prompt.
    if assertion_type in {"file_contains", "file_not_contains"}:
        if "text" not in normalized and "content" in normalized:
            normalized["text"] = normalized.pop("content")
    elif assertion_type == "frontmatter_has_key":
        if "field" not in normalized and "key" in normalized:
            normalized["field"] = normalized.pop("key")
    elif assertion_type in {"frontmatter_field_equals", "frontmatter_field_contains"}:
        if "field" not in normalized and "key" in normalized:
            normalized["field"] = normalized.pop("key")
        if assertion_type == "frontmatter_field_equals" and "value" not in normalized and "content" in normalized:
            normalized["value"] = normalized.pop("content")
        if assertion_type == "frontmatter_field_contains" and "text" not in normalized and "content" in normalized:
            normalized["text"] = normalized.pop("content")

    return normalized


def normalize_generated_environment(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Accept a few config-driven shapes for generated environment payloads."""
    normalized = deepcopy(payload)
    environment = normalized.get("environment")

    if not isinstance(environment, dict):
        if any(key in normalized for key in ("fixture", "assertions", "allowed_tools", "max_steps", "execution")):
            environment = {
                key: normalized.pop(key)
                for key in ("fixture", "assertions", "allowed_tools", "max_steps", "execution")
                if key in normalized
            }
        elif any(key in normalized for key in ("directories", "files", "notes", "folders")):
            environment = {
                "fixture": {
                    key: normalized.pop(key)
                    for key in ("directories", "files", "notes", "folders")
                    if key in normalized
                }
            }
        else:
            environment = {}

    if environment and not environment.get("fixture"):
        fixture = {
            key: normalized.pop(key)
            for key in ("directories", "files", "notes", "folders")
            if key in normalized
        }
        if fixture:
            environment["fixture"] = fixture

    normalized["environment"] = environment
    assertions = environment.get("assertions")
    if isinstance(assertions, list):
        environment["assertions"] = [_normalize_generated_assertion(assertion) for assertion in assertions]
    normalized.setdefault("system_context", {})
    normalized.setdefault("task_context", {})
    return normalized
