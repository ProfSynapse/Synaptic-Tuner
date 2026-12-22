"""Unified response parsing for multiple tool call formats.

This module provides a single, centralized implementation for parsing
model responses in different formats (ChatML, OpenAI, Mistral). This
eliminates code duplication across behavior_validator.py and other modules.

Supported formats:
- ChatML: 'tool_call: toolName\\narguments: {...}'
- OpenAI: dict with 'tool_calls' array containing function objects
- Mistral: '[TOOL_CALLS] [{\"name\": \"...\", \"arguments\": {...}}]'
- Qwen: '<tool_call>{\"name\": \"...\", \"arguments\": {...}}</tool_call>'
- Qwen3.5: '<tool_call><function=NAME><parameter=ARGUMENT>VALUE</parameter>…', with the tools' schemas
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Union, Sequence
from copy import deepcopy

from .configured_formats import (
    extract_lenient_wrapper_arguments,
    match_configured_wrapper,
    sanitize_wrapper_string_fields,
)
from .enums import ResponseType, ToolCallFormat
from .tool_call_parser import (
    UnreadableToolCall,
    _extract_object_field,
    _extract_string_field,
    has_native_tool_call,
    parse_native_tool_calls,
)
from .utilities import fix_json_newlines, repair_truncated_json, split_thinking

def _normalize_tool_arguments(args_raw: Any, function_name: Optional[str] = None, *, wrapper_specs=None) -> Dict[str, Any]:
    """Unwrap common nested wrapper shapes and return the effective args dict."""
    args = args_raw

    if isinstance(args, str):
        try:
            args = json.loads(args)
        except json.JSONDecodeError:
            lenient = extract_lenient_wrapper_arguments(args, specs=wrapper_specs)
            if lenient:
                return lenient
            try:
                args = json.loads(repair_truncated_json(args))
            except json.JSONDecodeError:
                return {}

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
                        args = json.loads(repair_truncated_json(inner))
                        continue
                    except json.JSONDecodeError:
                        return args if isinstance(args, dict) else {}
            if isinstance(inner, dict):
                args = inner
                continue
        break

    if isinstance(args, dict):
        args = sanitize_wrapper_string_fields(args, function_name=function_name, specs=wrapper_specs)
        return args

    return {}


@dataclass
class ParsedToolCall:
    """A single parsed tool call.

    Attributes:
        name: The tool/function name
        arguments: The arguments dict (parsed from JSON)
        raw: The raw arguments string (before JSON parsing)
    """

    name: str
    arguments: Dict[str, Any] = field(default_factory=dict)
    raw: Optional[str] = None


@dataclass
class ParsedResponse:
    """Parsed model response with extracted components.

    This provides a normalized view of the response regardless of the
    original format (ChatML, OpenAI, or Mistral).

    Attributes:
        text_content: Text content before/outside tool calls
        tool_calls: List of parsed tool calls
        format_detected: The format that was detected
        response_type: Classification of the response
        raw_response: The original raw response
        unreadable_calls: Why the reply's calls can't be read without guessing.
            None of them is in ``tool_calls`` then.
    """

    text_content: str = ""
    thinking: str = ""
    tool_calls: List[ParsedToolCall] = field(default_factory=list)
    format_detected: ToolCallFormat = ToolCallFormat.NONE
    response_type: ResponseType = ResponseType.EMPTY
    raw_response: Union[str, Dict[str, Any], None] = None
    unreadable_calls: List[str] = field(default_factory=list)
    _wrapper_specs: Optional[Sequence[Dict[str, Any]]] = field(default=None, repr=False, compare=False)

    @property
    def has_tool_calls(self) -> bool:
        """Check if response contains tool calls."""
        return len(self.tool_calls) > 0

    @property
    def tries_tool_calls(self) -> bool:
        """Check if response calls tools, readable or not."""
        return self.has_tool_calls or bool(self.unreadable_calls)

    @property
    def has_text(self) -> bool:
        """Check if response has meaningful text (> 20 chars)."""
        return len(self.text_content.strip()) > 20

    @property
    def first_tool_call(self) -> Optional[ParsedToolCall]:
        """Get the first tool call if present."""
        return self.tool_calls[0] if self.tool_calls else None

    @property
    def context(self) -> Optional[Dict[str, Any]]:
        """Extract context object from thinking block and tool arguments."""
        context_data = {}

        # 1. Extract from thinking block if available
        if self.thinking:
            try:
                thinking_json = json.loads(self.thinking)
                if isinstance(thinking_json, dict):
                    context_data.update(thinking_json)
            except json.JSONDecodeError:
                pass

        # 2. Extract from first tool call's top-level wrapper arguments
        if self.first_tool_call:
            wrapper_spec = match_configured_wrapper(
                self.first_tool_call.arguments,
                function_name=self.first_tool_call.name,
                specs=self._wrapper_specs,
            )
            if wrapper_spec is not None:
                for key in wrapper_spec.get("field_names", []):
                    if key == wrapper_spec.get("command_field"):
                        continue
                    val = self.first_tool_call.arguments.get(key)
                    if val is not None:
                        context_data[key] = val

        if not context_data:
            return None
        return context_data if self._wrapper_specs is None else deepcopy(context_data)

    def get_argument(self, key: str) -> Optional[Any]:
        """Get an argument value from the first tool call."""
        if self.first_tool_call:
            return self.first_tool_call.arguments.get(key)
        return None


def parse_response(
    response: Union[str, Dict[str, Any]],
    *,
    wrapper_specs=None,
    tool_schemas: Optional[Mapping[str, Mapping[str, Any]]] = None,
    cut_off: bool = False,
) -> ParsedResponse:
    """Parse a model response into normalized components.

    This is the main entry point for response parsing. It automatically
    detects the format and extracts tool calls and text content.

    ``wrapper_specs=None`` preserves the configured default registry. An
    explicit sequence, including empty, is retained independently of the
    caller and reused when extracting this response's context.

    Args:
        response: The raw model response (string or dict)
        tool_schemas: Tool name to the JSON Schema of its arguments. Calls in
            Qwen3.5's native format can't be read without it.
        cut_off: The model was stopped before it ended its reply. In the native
            format, which escapes nothing, even a complete-looking call may
            then be only the start of a longer one. After thinking, any call
            may still be a draft.

    Returns:
        ParsedResponse with all extracted components

    Example:
        parsed = parse_response(model_output)
        if parsed.has_tool_calls:
            tool_name = parsed.first_tool_call.name
            context = parsed.context
    """
    retained_specs = None if wrapper_specs is None else tuple(deepcopy(tuple(wrapper_specs)))
    if retained_specs is not None:
        response = deepcopy(response)
    result = ParsedResponse(raw_response=response, _wrapper_specs=retained_specs)

    if isinstance(response, dict):
        _parse_openai_format(response, result)
    elif isinstance(response, str):
        _parse_string_format(response, result, tool_schemas or {}, cut_off)

    # Determine response type based on content
    result.response_type = _classify_response_type(result)

    return result


def _parse_openai_format(response: Dict[str, Any], result: ParsedResponse) -> None:
    """Parse OpenAI format response with tool_calls array."""
    content = response.get("content") or ""
    split = split_thinking(content)
    result.thinking, result.text_content = split.thinking.strip(), split.answer

    tool_calls_data = response.get("tool_calls") or []
    if tool_calls_data and isinstance(tool_calls_data, list):
        result.format_detected = ToolCallFormat.OPENAI

        for tc in tool_calls_data:
            if not isinstance(tc, dict):
                continue

            function_data = tc.get("function", {})
            name = function_data.get("name", "")
            args_raw = function_data.get("arguments", "{}")

            # Parse arguments JSON
            args = _normalize_tool_arguments(args_raw, function_name=name, wrapper_specs=result._wrapper_specs)
            wrapper_spec = match_configured_wrapper(args, function_name=name, specs=result._wrapper_specs)
            if wrapper_spec is not None:
                name = wrapper_spec["wrapper_name"]

            result.tool_calls.append(ParsedToolCall(
                name=name,
                arguments=args if isinstance(args, dict) else {},
                raw=args_raw if isinstance(args_raw, str) else None,
            ))


def _parse_string_format(
    response: str, result: ParsedResponse, tool_schemas: Mapping[str, Mapping[str, Any]], cut_off: bool
) -> None:
    """Parse string format response (Qwen, ChatML, or Mistral)."""
    # A call inside thinking is only a draft: read calls from the answer alone.
    split = split_thinking(response)
    result.thinking = split.thinking.strip()
    _parse_answer(split.answer, result, tool_schemas, cut_off)
    if split.callable_text != split.answer:
        # Some of the answer may be thinking. Its text counts, its calls don't.
        text_content, tried = result.text_content, result.tries_tool_calls
        result.tool_calls, result.unreadable_calls = [], []
        _parse_answer(split.callable_text, result, tool_schemas, cut_off)
        result.text_content = text_content
        if tried and not split.callable_text:
            result.unreadable_calls = ["it is unclear whether the call belongs to the thinking"]
    if result.tool_calls and cut_off and split.has_tags:
        # The closing tag may only have been mentioned. A finished reply would
        # show that by closing its thinking again.
        result.tool_calls = []
        result.unreadable_calls = ["the reply was cut off, so its call may still belong to the thinking"]
    elif split.calls_in_unclosed and not cut_off and not result.tries_tool_calls:
        result.unreadable_calls = ["the call stands inside thinking that was never closed"]


def _parse_answer(
    target_response: str, result: ParsedResponse, tool_schemas: Mapping[str, Mapping[str, Any]], cut_off: bool
) -> None:
    """Read tool calls and text from the part of a reply that is not thinking."""
    if has_native_tool_call(target_response):
        _parse_native_format(target_response, result, tool_schemas, cut_off)
    elif "<tool_call>" in target_response:
        _parse_qwen_format(target_response, result)
    elif "[TOOL_CALLS]" in target_response:
        _parse_mistral_format(target_response, result)
    elif "tool_call:" in target_response:
        _parse_chatml_format(target_response, result)
    else:
        # No tool calls, just text
        result.text_content = target_response.strip()
        result.format_detected = ToolCallFormat.NONE


def _parse_native_format(
    response: str, result: ParsedResponse, tool_schemas: Mapping[str, Mapping[str, Any]], cut_off: bool
) -> None:
    """Parse Qwen3.5 format: <tool_call><function=NAME><parameter=ARGUMENT>VALUE</parameter>…"""
    result.format_detected = ToolCallFormat.QWEN_NATIVE
    result.text_content = re.split("<tool_call>|<function=", response, maxsplit=1)[0].strip()
    try:
        calls = parse_native_tool_calls(response, tool_schemas, cut_off=cut_off)
    except UnreadableToolCall as problem:
        result.unreadable_calls = [str(problem)]
        return
    result.tool_calls = [ParsedToolCall(name=name, arguments=arguments, raw=raw) for name, arguments, raw in calls]


def _parse_qwen_format(response: str, result: ParsedResponse) -> None:
    """Parse Qwen format: <tool_call>{"name": "...", "arguments": {...}}</tool_call>

    This format is used by Qwen models trained with ChatML templates.
    The tool call is wrapped in <tool_call>...</tool_call> tags and contains
    a JSON object with "name" and "arguments" fields.
    """
    result.format_detected = ToolCallFormat.QWEN

    # Extract text before first <tool_call>
    parts = response.split("<tool_call>", 1)
    result.text_content = parts[0].strip()

    # Find all <tool_call>...</tool_call> blocks
    tool_call_pattern = re.compile(
        r'<tool_call>\s*([\s\S]*?)\s*</tool_call>',
        re.IGNORECASE
    )

    for match in tool_call_pattern.finditer(response):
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

        if tool_obj and isinstance(tool_obj, dict):
            name = tool_obj.get("name", "")
            args = tool_obj.get("arguments", {})

            # Arguments might be a string that needs parsing
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except json.JSONDecodeError:
                    args = {}
            if isinstance(args, dict):
                args = sanitize_wrapper_string_fields(args, function_name=name, specs=result._wrapper_specs)
                wrapper_spec = match_configured_wrapper(args, function_name=name, specs=result._wrapper_specs)
                if wrapper_spec is not None:
                    name = wrapper_spec["wrapper_name"]

            result.tool_calls.append(ParsedToolCall(
                name=name,
                arguments=args if isinstance(args, dict) else {},
                raw=json_content,
            ))
        else:
            # Fallback: Try to extract name and arguments separately
            name = _extract_string_field(json_content, "name")
            if name:
                args = {}
                raw = json_content

                args_str = _extract_object_field(json_content, "arguments")
                if args_str:
                    try:
                        args = json.loads(args_str)
                    except json.JSONDecodeError:
                        # Try fixing newlines in arguments
                        try:
                            fixed_args = fix_json_newlines(args_str)
                            args = json.loads(fixed_args)
                        except json.JSONDecodeError:
                            pass
                if isinstance(args, dict):
                    args = sanitize_wrapper_string_fields(args, function_name=name, specs=result._wrapper_specs)
                    wrapper_spec = match_configured_wrapper(args, function_name=name, specs=result._wrapper_specs)
                    if wrapper_spec is not None:
                        name = wrapper_spec["wrapper_name"]

                result.tool_calls.append(ParsedToolCall(
                    name=name,
                    arguments=args if isinstance(args, dict) else {},
                    raw=raw,
                ))


def _parse_mistral_format(response: str, result: ParsedResponse) -> None:
    """Parse Mistral format: [TOOL_CALLS] [{...}]"""
    result.format_detected = ToolCallFormat.MISTRAL

    parts = response.split("[TOOL_CALLS]", 1)
    result.text_content = parts[0].strip()

    if len(parts) < 2:
        return

    json_part = parts[1].strip()
    if not json_part.startswith("["):
        return

    # Find the matching closing bracket
    try:
        tool_calls_array = _extract_json_array(json_part)
        for tc in tool_calls_array:
            if not isinstance(tc, dict):
                continue

            name = tc.get("name", "")
            args = tc.get("arguments", {})

            # Arguments might be a string that needs parsing
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except json.JSONDecodeError:
                    args = {}

            result.tool_calls.append(ParsedToolCall(
                name=name,
                arguments=args if isinstance(args, dict) else {},
            ))
    except (json.JSONDecodeError, ValueError):
        pass


def _parse_chatml_format(response: str, result: ParsedResponse) -> None:
    """Parse ChatML format: tool_call: toolName\\narguments: {...}"""
    result.format_detected = ToolCallFormat.CHATML

    # Extract text before first tool_call
    parts = response.split("tool_call:", 1)
    result.text_content = parts[0].strip()

    if len(parts) < 2:
        return

    # Find all tool calls
    tool_call_pattern = re.compile(
        r'tool_call:\s*(\w+)\s*\narguments:\s*(\{.*?\})\s*(?:\n\n|Result:|$)',
        re.DOTALL
    )

    for match in tool_call_pattern.finditer(response):
        name = match.group(1)
        args_raw = match.group(2)

        try:
            args = json.loads(args_raw)
        except json.JSONDecodeError:
            args = {}

        result.tool_calls.append(ParsedToolCall(
            name=name,
            arguments=args if isinstance(args, dict) else {},
            raw=args_raw,
        ))

    # If regex didn't find any, try simpler extraction
    if not result.tool_calls:
        name_match = re.search(r'tool_call:\s*(\w+)', response)
        args_match = re.search(r'arguments:\s*(\{.*?\})', response, re.DOTALL)

        if name_match:
            name = name_match.group(1)
            args = {}
            args_raw = None

            if args_match:
                args_raw = args_match.group(1)
                try:
                    args = json.loads(args_raw)
                except json.JSONDecodeError:
                    pass

            result.tool_calls.append(ParsedToolCall(
                name=name,
                arguments=args if isinstance(args, dict) else {},
                raw=args_raw,
            ))


def _extract_json_array(json_str: str) -> List[Any]:
    """Extract a JSON array from a string, handling nested brackets.

    Args:
        json_str: String starting with '['

    Returns:
        Parsed JSON array

    Raises:
        ValueError: If no valid JSON array found
    """
    bracket_count = 0
    for i, char in enumerate(json_str):
        if char == "[":
            bracket_count += 1
        elif char == "]":
            bracket_count -= 1
            if bracket_count == 0:
                return json.loads(json_str[:i + 1])

    raise ValueError("No matching closing bracket found")


def _classify_response_type(parsed: ParsedResponse) -> ResponseType:
    """Classify the response type based on content.

    Args:
        parsed: The parsed response

    Returns:
        ResponseType classification
    """
    has_text = parsed.has_text
    has_tool = parsed.has_tool_calls

    if has_text and has_tool:
        return ResponseType.TOOL_TEXT
    elif has_tool and not has_text:
        return ResponseType.TOOL_ONLY
    elif has_text and not has_tool:
        return ResponseType.TEXT_ONLY
    else:
        return ResponseType.EMPTY


# ---------------------------------------------------------------------------
# Convenience Functions (for backwards compatibility)
# ---------------------------------------------------------------------------

def detect_response_type(response: Union[str, Dict[str, Any]], *, wrapper_specs=None) -> str:
    """Detect the response type from model output.

    This is a convenience wrapper that returns the string value
    for backwards compatibility.

    Args:
        response: Model response

    Returns:
        String response type: "tool_only", "text_only", "tool_text", or "empty"
    """
    parsed = parse_response(response, wrapper_specs=wrapper_specs)
    return str(parsed.response_type)


def extract_arguments_from_response(
    response: Union[str, Dict[str, Any]], *, wrapper_specs=None
) -> Optional[Dict[str, Any]]:
    """Extract full arguments dict from first tool call.

    Args:
        response: Model response

    Returns:
        Arguments dict or None if no tool call found
    """
    parsed = parse_response(response, wrapper_specs=wrapper_specs)
    if parsed.first_tool_call:
        return parsed.first_tool_call.arguments
    return None


def extract_context_from_response(
    response: Union[str, Dict[str, Any]], *, wrapper_specs=None
) -> Optional[Dict[str, Any]]:
    """Extract context object from first tool call's arguments.

    Args:
        response: Model response

    Returns:
        Context dict or None if not found
    """
    parsed = parse_response(response, wrapper_specs=wrapper_specs)
    return parsed.context


def extract_tool_name_from_response(
    response: Union[str, Dict[str, Any]], *, wrapper_specs=None
) -> Optional[str]:
    """Extract the tool name from first tool call.

    Args:
        response: Model response

    Returns:
        Tool name or None if no tool call found
    """
    parsed = parse_response(response, wrapper_specs=wrapper_specs)
    if parsed.first_tool_call:
        return parsed.first_tool_call.name
    return None


def extract_limit_from_response(
    response: Union[str, Dict[str, Any]], *, wrapper_specs=None
) -> Optional[int]:
    """Extract the 'limit' parameter from tool call arguments.

    Args:
        response: Model response

    Returns:
        Limit value as int, or None if not found
    """
    parsed = parse_response(response, wrapper_specs=wrapper_specs)
    limit = parsed.get_argument("limit")
    if limit is not None:
        try:
            return int(limit)
        except (ValueError, TypeError):
            pass
    return None


def get_text_content(response: Union[str, Dict[str, Any]], *, wrapper_specs=None) -> str:
    """Extract text content from response (excluding tool call markers).

    Args:
        response: Model response

    Returns:
        Text content string
    """
    parsed = parse_response(response, wrapper_specs=wrapper_specs)
    return parsed.text_content


def get_text_length(response: Union[str, Dict[str, Any]], *, wrapper_specs=None) -> int:
    """Get length of text content in response.

    Args:
        response: Model response

    Returns:
        Length of text content
    """
    return len(get_text_content(response, wrapper_specs=wrapper_specs))
