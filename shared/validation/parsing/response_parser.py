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
    match_configured_wrapper,
    sanitize_wrapper_string_fields,
)
from .enums import ResponseType, ToolCallFormat
from .tool_call_parser import (
    UnreadableToolCall,
    has_native_tool_call,
    json_call_start,
    parse_json_tool_calls,
    parse_native_tool_calls,
    read_json_arguments,
)
from .utilities import split_thinking


@dataclass
class ParsedToolCall:
    """A single parsed tool call.

    Attributes:
        name: The tool/function name
        arguments: The arguments dict (parsed from JSON)
        raw: The raw arguments string (before JSON parsing)
        problem: Why the arguments of a structured call can't be read. They are
            empty then, and the call must not run.
    """

    name: str
    arguments: Dict[str, Any] = field(default_factory=dict)
    raw: Optional[str] = None
    problem: Optional[str] = None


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

            raw = args_raw if isinstance(args_raw, str) else None
            try:
                # Servers send no arguments, or empty ones, for a tool that takes none.
                arguments = {} if args_raw in (None, "") else read_json_arguments(args_raw)
            except UnreadableToolCall as problem:
                result.tool_calls.append(ParsedToolCall(name=name, raw=raw, problem=str(problem)))
                continue
            result.tool_calls.append(_wrapped_call(name, arguments, raw, result._wrapper_specs))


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
    native = has_native_tool_call(target_response)
    if native:
        start = re.search("<tool_call>|<function=", target_response).start()
    else:
        start = json_call_start(target_response)
    if start is None:
        # No tool calls, just text
        result.text_content = target_response.strip()
        result.format_detected = ToolCallFormat.NONE
        return

    result.text_content = target_response[:start].strip()
    result.format_detected = ToolCallFormat.QWEN_NATIVE if native else _json_format(target_response[start:])
    try:
        if native:
            calls = parse_native_tool_calls(target_response, tool_schemas, cut_off=cut_off)
        else:
            calls = parse_json_tool_calls(target_response)
    except UnreadableToolCall as problem:
        result.unreadable_calls = [str(problem)]
        return
    result.tool_calls = [
        _wrapped_call(name, arguments, raw, result._wrapper_specs) for name, arguments, raw in calls
    ]


def _json_format(call: str) -> ToolCallFormat:
    if call.startswith(("<tool_call>", "</tool_call>")):
        return ToolCallFormat.QWEN
    return ToolCallFormat.MISTRAL if call.startswith("[TOOL_CALLS]") else ToolCallFormat.CHATML


def _wrapped_call(name: str, arguments: Dict[str, Any], raw: Optional[str], specs) -> ParsedToolCall:
    """The call, under its wrapper's configured name if it is one."""
    arguments = sanitize_wrapper_string_fields(arguments, function_name=name, specs=specs)
    wrapper_spec = match_configured_wrapper(arguments, function_name=name, specs=specs)
    return ParsedToolCall(
        name=name if wrapper_spec is None else wrapper_spec["wrapper_name"], arguments=arguments, raw=raw
    )


def _classify_response_type(parsed: ParsedResponse) -> ResponseType:
    """Classify the response type based on content.

    Args:
        parsed: The parsed response

    Returns:
        ResponseType classification
    """
    has_text = parsed.has_text
    has_tool = parsed.tries_tool_calls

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
