"""Scripted earlier turns for mid-conversation episodes.

An environment config may carry a ``history`` list. The episode then starts
part-way through a conversation: the earlier turns are replayed through the
real environment before the first live turn, so the runtime state, the loaded
tool groups and every tool result the model sees in that history are exactly
what the environment produces. Nothing in the history is scored or trained.

Each item has one key::

    history:
      - user: Which crops are in bed-1?
      - tool_calls:
          - {name: load_tool_group, arguments: {group: planting}}
      - tool_calls:
          - {name: planting_list_crops, arguments: {bed: bed-1}}
      - assistant: Bed-1 has tomato and basil.

``user`` and ``assistant`` are plain text turns; ``tool_calls`` is one
assistant turn that calls the listed tools. The new request the episode is
about follows the history.

SynthChat replays the history while generating (:func:`replay_history_step`).
An env-GRPO rollout gets the history as part of its prompt, with earlier tool
calls rendered as text the way SFT rows render them, and replays those turns
(:func:`replay_prompt_history`), checking that each tool result in the prompt
is the one the environment produces now.
"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Mapping, Optional, Sequence, Union

from .tool_executor import format_tool_results_message

HISTORY_KEY = "history"

# Trace kinds for replayed history. Projections keep them as context and never
# make them training targets.
TRACE_HISTORY_USER = "history_user"
TRACE_HISTORY_ASSISTANT = "history_assistant"
TRACE_HISTORY_TOOL_FEEDBACK = "history_tool_feedback"
TRACE_HISTORY_TOOL_CONTEXT = "history_tool_context"
# tool_list delivery: one native ``tool`` message per earlier tool call.
TRACE_HISTORY_TOOL_RESULT = "history_tool_result"
HISTORY_TRACE_KINDS = frozenset(
    {
        TRACE_HISTORY_USER,
        TRACE_HISTORY_ASSISTANT,
        TRACE_HISTORY_TOOL_FEEDBACK,
        TRACE_HISTORY_TOOL_CONTEXT,
        TRACE_HISTORY_TOOL_RESULT,
    }
)

_STEP_KEYS = ("user", "assistant", "tool_calls")
_CALL_KEYS = {"name", "arguments"}


class EnvironmentHistoryError(ValueError):
    """The ``history`` block is malformed or did not replay cleanly."""


def parse_history(environment_config: Optional[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    """Parse ``environment.history`` into replay steps (empty when absent).

    Returns ``{"role": "user", "content": str}`` and
    ``{"role": "assistant", "message": {...}}`` steps, where ``message`` is an
    OpenAI-style assistant message (``content`` and optional ``tool_calls``
    with JSON-string arguments).
    """
    if not isinstance(environment_config, Mapping):
        return []
    raw = environment_config.get(HISTORY_KEY)
    if raw is None:
        return []
    if not isinstance(raw, list) or not raw:
        raise EnvironmentHistoryError("environment.history must be a non-empty list of turns")
    steps = parse_steps(raw, "environment.history")
    if steps[0]["role"] != "user":
        raise EnvironmentHistoryError("environment.history must start with a user turn")
    return steps


def parse_steps(raw: Sequence[Any], where_prefix: str) -> List[Dict[str, Any]]:
    """Parse ``user`` / ``assistant`` / ``tool_calls`` items into replay steps (see :func:`parse_history`)."""
    steps: List[Dict[str, Any]] = []
    for position, item in enumerate(raw, start=1):
        where = f"{where_prefix}[{position}]"
        if not isinstance(item, Mapping) or len(item) != 1 or next(iter(item)) not in _STEP_KEYS:
            raise EnvironmentHistoryError(f"{where} must have exactly one key: {', '.join(_STEP_KEYS)}")
        key, value = next(iter(item.items()))
        if key in {"user", "assistant"}:
            if not isinstance(value, str) or not value.strip():
                raise EnvironmentHistoryError(f"{where}.{key} must be non-empty text")
            if key == "user":
                steps.append({"role": "user", "content": value.strip()})
            else:
                steps.append({"role": "assistant", "message": {"role": "assistant", "content": value.strip()}})
            continue
        steps.append({"role": "assistant", "message": _tool_call_message(value, where, position)})
    return steps


def _tool_call_message(value: Any, where: str, position: int) -> Dict[str, Any]:
    if not isinstance(value, list) or not value:
        raise EnvironmentHistoryError(f"{where}.tool_calls must be a non-empty list of calls")
    calls: List[Dict[str, Any]] = []
    for number, call in enumerate(value, start=1):
        call_where = f"{where}.tool_calls[{number}]"
        if not isinstance(call, Mapping):
            raise EnvironmentHistoryError(f"{call_where} must be a mapping with name and arguments")
        unknown = sorted(set(call) - _CALL_KEYS)
        if unknown:
            raise EnvironmentHistoryError(f"{call_where} has unknown keys: {', '.join(map(str, unknown))}")
        name = call.get("name")
        if not isinstance(name, str) or not name.strip():
            raise EnvironmentHistoryError(f"{call_where}.name must be a tool name")
        arguments = call.get("arguments", {})
        if not isinstance(arguments, Mapping):
            raise EnvironmentHistoryError(f"{call_where}.arguments must be a mapping")
        calls.append(
            {
                "id": f"call_history_{position}_{number}",
                "type": "function",
                "function": {"name": name.strip(), "arguments": json.dumps(dict(arguments), ensure_ascii=False)},
            }
        )
    return {"role": "assistant", "content": None, "tool_calls": calls}


def has_tool_calls(message: Union[Mapping[str, Any], str]) -> bool:
    """Whether an assistant message (structured, or text as a model writes it) calls tools."""
    if isinstance(message, str):
        from shared.validation.parsing.response_parser import parse_response

        return parse_response(message).tries_tool_calls
    return bool(message.get("tool_calls"))


def replay_history_step(
    session: Any,
    message: Union[Mapping[str, Any], str],
    tool_result_format: str,
) -> List[Dict[str, str]]:
    """Replay one earlier assistant turn; return the messages that follow it.

    ``message`` is a structured assistant message (SynthChat) or the text a
    model writes (an env-GRPO prompt), executed the same way as a live turn.
    The tool results are rendered exactly as the live loop renders them, then
    any environment context messages. A text-only turn runs nothing.
    """
    if not has_tool_calls(message):
        return []
    step = session.execute_history_response(message if isinstance(message, str) else dict(message))
    follow: List[Dict[str, str]] = [
        {
            "role": "user",
            "content": format_tool_results_message(
                executions=step.executed_tools,
                issues=step.issues,
                format_name=tool_result_format,
            ),
        }
    ]
    follow.extend(dict(context) for context in getattr(step, "context_messages", None) or [])
    return follow


def replay_prompt_history(
    session: Any,
    prompt_messages: Sequence[Mapping[str, Any]],
    tool_result_format: str,
) -> int:
    """Replay the assistant tool-call turns already in a rollout prompt.

    Assistant messages carry their tool calls as text, the way the model
    writes them, and run exactly as a live completion would. Each replayed
    turn must be followed in the prompt by exactly the messages the
    environment produces now; otherwise the prompt and the environment
    disagree and :class:`EnvironmentHistoryError` is raised. Returns the
    number of replayed turns.
    """
    replayed = 0
    for index, message in enumerate(prompt_messages):
        if message.get("role") != "assistant":
            continue
        payload = dict(message) if message.get("tool_calls") else str(message.get("content") or "")
        if not has_tool_calls(payload):
            continue
        expected = replay_history_step(session, payload, tool_result_format)
        actual = [
            {"role": item.get("role"), "content": item.get("content")}
            for item in prompt_messages[index + 1:index + 1 + len(expected)]
        ]
        if actual != expected:
            raise EnvironmentHistoryError(
                f"prompt history turn at message {index + 1} does not match the environment: "
                "its tool results differ from what the environment returns now"
            )
        replayed += 1
    return replayed
