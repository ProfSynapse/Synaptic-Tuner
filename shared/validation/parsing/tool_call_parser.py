"""
Parser for native tool call formats (Mistral, Qwen, Gemma).

Converts text-based tool calls to OpenAI-compatible structured format.

A call inside the model's thinking is only a draft and is never returned.

Supported formats:
- Mistral: [TOOL_CALLS] [{"name": "...", "arguments": {...}}]
- Qwen: <tool_call>{"name": "...", "arguments": {...}}</tool_call>
- Gemma: <|tool_call>call:function_name{"arg":"val"}<tool_call|>
"""
from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional, Tuple

from .utilities import fix_json_newlines, split_thinking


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
