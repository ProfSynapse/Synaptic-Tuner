"""Shared environment-backed agentic episode runner."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence

from shared.agentic_judge import AgenticJudgeResult
from shared.environments import EnvironmentSession
from shared.environments.history import (
    TRACE_HISTORY_ASSISTANT,
    TRACE_HISTORY_TOOL_CONTEXT,
    TRACE_HISTORY_TOOL_FEEDBACK,
    TRACE_HISTORY_TOOL_RESULT,
    TRACE_HISTORY_USER,
    replay_history_step,
)
from shared.environments.final_text import strip_reasoning
from shared.environments.tool_executor import format_tool_results_message
from shared.environments.tool_loading import tool_message_content


class ReviewStopped(Exception):
    """No approved response. End the episode before recording or running a proposal."""


@dataclass
class AgenticModelResponse:
    """Normalized model response for one agentic turn."""

    message: Any
    raw: Optional[Dict[str, Any]] = None
    latency_s: float = 0.0


@dataclass
class AgenticEpisodeTurn:
    """Trace for one agentic turn."""

    turn_index: int
    response: AgenticModelResponse
    validation: Any
    environment_step: Any = None
    judge_result: Optional[AgenticJudgeResult] = None
    final_text_turn: bool = False


@dataclass
class AgenticEpisodeResult:
    """Aggregate result for a shared environment-backed episode."""

    final_response: Any
    final_raw: Optional[Dict[str, Any]]
    total_latency_s: float
    conversation_trace: List[Dict[str, Any]] = field(default_factory=list)
    messages: List[Dict[str, Any]] = field(default_factory=list)
    turns: List[AgenticEpisodeTurn] = field(default_factory=list)
    judge_trace: List[Dict[str, Any]] = field(default_factory=list)
    stop_reason: str = "max_turns_reached"
    environment_result: Any = None
    final_text_required: bool = False
    final_text_satisfied: bool = False
    validation_retries: int = 0


def run_environment_episode(
    *,
    initial_messages: Sequence[Mapping[str, Any]],
    session: EnvironmentSession,
    respond: Callable[[Sequence[Mapping[str, Any]], int], AgenticModelResponse],
    validate: Callable[[Any], Any],
    max_turns: int = 6,
    max_tool_steps: int = 0,
    stop_on_text_response: bool = True,
    stop_on_environment_pass: bool = False,
    continue_on_execution_error: bool = False,
    stuck_repeat_limit: int = 2,
    no_progress_window: int = 3,
    tool_result_format: str = "json",
    expected_tools: Optional[Sequence[str]] = None,
    require_expected_tools: bool = False,
    stringify_response: Optional[Callable[[Any], str]] = None,
    judge_turn: Optional[Callable[[Dict[str, Any]], AgenticJudgeResult]] = None,
    judge_feedback_visible_to_model: bool = False,
    judge_stop_on_hard_failure: bool = False,
    require_final_text_after_pass: bool = False,
    final_text_prompt: Optional[str] = None,
    continue_on_validation_error: bool = False,
    max_validation_retries: int = 2,
    validation_feedback_prompt: Optional[str] = None,
    history: Sequence[Mapping[str, Any]] = (),
    native_inputs_only: bool = False,
    resend_reasoning: bool = False,
) -> AgenticEpisodeResult:
    """Run a multi-turn environment episode with shared loop semantics.

    When ``continue_on_validation_error`` is set, an assistant turn that fails
    response validation is answered with a validation-feedback user message
    instead of ending the episode, up to ``max_validation_retries`` times per
    episode. The rejected turn and the feedback stay in the conversation so the
    model can correct its own message; the feedback is traced as
    ``validation_feedback``.

    ``history`` (from :func:`shared.environments.history.parse_history`) is
    replayed through ``session`` first and placed after the leading system
    messages, so the episode starts part-way through a conversation. Its
    trace entries use the ``history_*`` kinds and are never training targets.

    ``native_inputs_only`` (tool_list delivery with a natively-called model):
    the model is shown exactly what a deployed model would be shown, so no
    final-text request is added after the environment passes; the episode
    waits for the model's own text reply. ``resend_reasoning`` puts each
    earlier step's ``reasoning_content`` back on its assistant message;
    by default it is dropped, as a deployed harness drops it.
    """
    messages = [dict(message) for message in initial_messages]
    validation_retries = 0
    conversation_trace = _messages_to_trace(messages)
    stringify = stringify_response or _default_stringify_response
    if history:
        history_loading = getattr(session, "tool_loading", None)
        messages, conversation_trace = _replay_history(
            messages=messages,
            trace=conversation_trace,
            history=history,
            session=session,
            stringify=stringify,
            tool_result_format=tool_result_format,
            native=bool(history_loading is not None and history_loading.config.tool_list_delivery),
        )
    turns: List[AgenticEpisodeTurn] = []
    final_response: Any = None
    final_raw: Optional[Dict[str, Any]] = None
    total_latency_s = 0.0
    stop_reason = "max_turns_reached"
    judge_trace: List[Dict[str, Any]] = []
    awaiting_final_text = False
    final_text_satisfied = False
    # Tool-loading ``delivery: tool_list``: the request carries the tool list
    # in force; assistant turns stay native tool_calls and every result is a
    # tool-role message. Nothing is shown to the model in user messages.
    tool_loading = getattr(session, "tool_loading", None)
    tool_list_mode = bool(tool_loading is not None and tool_loading.config.tool_list_delivery)
    # In tool_list mode the final-text request reaches the generating model
    # only; it is not part of the transcript.
    teacher_only_message: Optional[Dict[str, Any]] = None

    for turn_index in range(1, max_turns + 1):
        view = messages if teacher_only_message is None else [*messages, teacher_only_message]
        follows = str(view[-1].get("role")) if view else None
        try:
            response = respond(view, turn_index)
        except ReviewStopped:
            stop_reason = "review_stopped"
            final_response = final_raw = None
            break
        total_latency_s += float(response.latency_s or 0.0)
        final_response = response.message
        final_raw = response.raw

        assistant_trace_entry_index = len(conversation_trace)
        conversation_trace.append(
            {
                "role": "assistant",
                "kind": "assistant_response",
                "content": stringify(response.message),
                "raw": response.message,
                "turn_index": turn_index,
            }
        )
        if tool_list_mode:
            conversation_trace[assistant_trace_entry_index]["tools"] = tool_loading.tool_list()
            # What this step answered: a user message, or a tool result; and
            # for a tool result, which kind (a load, a normal result, an error).
            conversation_trace[assistant_trace_entry_index]["follows"] = follows
            conversation_trace[assistant_trace_entry_index]["follows_detail"] = _follows_detail(
                follows, session, tool_loading.config.loader.name
            )

        validation = validate(response.message)
        turns.append(AgenticEpisodeTurn(turn_index=turn_index, response=response, validation=validation))
        if not _validation_passed(validation):
            if continue_on_validation_error and validation_retries < max_validation_retries:
                validation_retries += 1
                feedback = format_validation_feedback_message(validation, validation_feedback_prompt)
                messages.append({"role": "assistant", "content": stringify(response.message)})
                messages.append({"role": "user", "content": feedback})
                conversation_trace.append(
                    {
                        "role": "user",
                        "kind": "validation_feedback",
                        "content": feedback,
                        "turn_index": turn_index,
                    }
                )
                continue
            stop_reason = "schema_validation_failed"
            break

        if tool_list_mode:
            messages.append(_native_assistant_message(response.message, resend_reasoning=resend_reasoning))
        else:
            messages.append({"role": "assistant", "content": stringify(response.message)})

        if awaiting_final_text and native_inputs_only and _response_has_tool_calls(validation, response.message):
            # Natively, looking further after the checks pass is allowed: the
            # model was never told the task is done, so carry on.
            awaiting_final_text = False
        if awaiting_final_text:
            turns[-1].final_text_turn = True
            judge_result = _run_turn_judge(
                judge_turn=judge_turn,
                judge_trace=judge_trace,
                messages=messages,
                response=response,
                validation=validation,
                environment_step=None,
                turn_index=turn_index,
                environment_preview=None,
                tool_feedback=None,
            )
            turns[-1].judge_result = judge_result
            if judge_result is not None and judge_result.hard_failure and judge_stop_on_hard_failure:
                stop_reason = "judge_hard_failure"
                break
            if _response_has_tool_calls(validation, response.message):
                stop_reason = "final_text_tool_calls_emitted"
                break
            if not strip_reasoning(_extract_text_content(response.message)).strip():
                stop_reason = "final_text_missing"
                break
            final_text_satisfied = True
            stop_reason = "environment_passed_final_text"
            break

        step = session.execute_response(response.message)
        turns[-1].environment_step = step
        step_tool_loading_events = getattr(step, "tool_loading_events", None)
        if step_tool_loading_events is not None:
            # Per-turn tool-loading outcomes on the assistant turn that caused
            # them, so projections can tell mistaken turns from clean ones.
            conversation_trace[assistant_trace_entry_index]["tool_loading_events"] = list(step_tool_loading_events)

        if step.hard_error:
            stop_reason = "environment_execution_failed"
            break

        expected_tools_for_check = expected_tools if require_expected_tools else None
        environment_preview = session.finalize(
            expected_tools=expected_tools_for_check,
            total_turns=turn_index,
            stop_reason="preview",
        )

        has_tool_calls = _response_has_tool_calls(validation, response.message)
        feedback = None
        if tool_list_mode:
            if has_tool_calls:
                tool_messages = _native_tool_messages(response.message, step.executed_tools)
                for tool_message in tool_messages:
                    messages.append(tool_message)
                    conversation_trace.append({"kind": "tool_result", **tool_message, "turn_index": turn_index})
                feedback = "\n\n".join(message["content"] for message in tool_messages)
        elif has_tool_calls or (step.recoverable_error and continue_on_execution_error):
            feedback = format_tool_results_message(
                executions=step.executed_tools,
                issues=step.issues,
                format_name=tool_result_format,
            )
            messages.append({"role": "user", "content": feedback})
            conversation_trace.append(
                {
                    "role": "user",
                    "kind": "tool_feedback",
                    "content": feedback,
                    "turn_index": turn_index,
                }
            )
        for context_message in getattr(step, "context_messages", None) or []:
            # Environment context that follows the tool results (for example
            # newly loaded tool schemas). The GRPO rollout appends the same
            # messages in the same place, so both show identical text.
            messages.append(dict(context_message))
            conversation_trace.append(
                {
                    "role": context_message["role"],
                    "kind": "tool_context",
                    "content": context_message["content"],
                    "turn_index": turn_index,
                }
            )
            feedback = context_message["content"] if feedback is None else f"{feedback}\n\n{context_message['content']}"

        judge_result = _run_turn_judge(
            judge_turn=judge_turn,
            judge_trace=judge_trace,
            messages=messages,
            response=response,
            validation=validation,
            environment_step=step,
            turn_index=turn_index,
            environment_preview=environment_preview,
            tool_feedback=feedback,
        )
        turns[-1].judge_result = judge_result
        if judge_result is not None and judge_result.hard_failure and judge_stop_on_hard_failure:
            stop_reason = "judge_hard_failure"
            break
        if judge_result is not None and judge_feedback_visible_to_model and judge_result.feedback_to_model:
            messages.append({"role": "user", "content": judge_result.feedback_to_model})
            conversation_trace.append(
                {
                    "role": "user",
                    "kind": "judge_feedback",
                    "content": judge_result.feedback_to_model,
                    "turn_index": turn_index,
                }
            )
        # A preview whose final-reply checks were skipped proves nothing about
        # them: never end or nudge on it; wait for the model's own reply.
        final_text_pending = bool(getattr(environment_preview, "final_text_pending", False))
        if stop_on_environment_pass and environment_preview.passed and not final_text_pending:
            if require_final_text_after_pass:
                awaiting_final_text = True
                completion_prompt = final_text_prompt or (
                    "The task is complete. Reply to the user with a brief final text-only response. "
                    "Do not call any more tools."
                )
                if tool_list_mode and native_inputs_only:
                    continue
                if tool_list_mode:
                    teacher_only_message = {"role": "user", "content": completion_prompt}
                    continue
                messages.append({"role": "user", "content": completion_prompt})
                conversation_trace.append(
                    {
                        "role": "user",
                        "kind": "final_text_request",
                        "content": completion_prompt,
                        "turn_index": turn_index,
                    }
                )
                continue
            stop_reason = "environment_passed"
            break

        if max_tool_steps and len(session.executed_tools) > max_tool_steps:
            stop_reason = "max_tool_steps_exceeded"
            break

        stuck_reason = _detect_stuck_episode(
            session.steps,
            repeat_limit=stuck_repeat_limit,
            no_progress_window=no_progress_window,
        )
        if stuck_reason:
            stop_reason = stuck_reason
            break

        if has_tool_calls or (step.recoverable_error and continue_on_execution_error) or (
            judge_result is not None and judge_feedback_visible_to_model and judge_result.feedback_to_model
        ):
            continue

        if require_final_text_after_pass and not environment_preview.passed:
            stop_reason = "text_response_before_completion"
            break

        if stop_on_text_response:
            stop_reason = "text_response"
            if final_text_pending:
                # The model replied on its own after the work; the final
                # finalize judges that reply.
                final_text_satisfied = bool(strip_reasoning(_extract_text_content(response.message)).strip())
            break

    final_text, transcript = _final_reply_and_sources(messages, final_response, validation_ok=bool(turns) and _validation_passed(turns[-1].validation))
    environment_result = session.finalize(
        expected_tools=expected_tools if require_expected_tools else None,
        total_turns=len(turns),
        stop_reason=stop_reason,
        final_text=final_text,
        transcript=transcript,
        final=True,
    )
    return AgenticEpisodeResult(
        final_response=final_response,
        final_raw=final_raw,
        total_latency_s=total_latency_s,
        conversation_trace=conversation_trace,
        messages=messages,
        turns=turns,
        judge_trace=judge_trace,
        stop_reason=stop_reason,
        environment_result=environment_result,
        final_text_required=require_final_text_after_pass,
        final_text_satisfied=final_text_satisfied,
        validation_retries=validation_retries,
    )


DEFAULT_VALIDATION_FEEDBACK_PROMPT = (
    "Your previous assistant message failed response validation and was not executed. "
    "Return a corrected assistant message in the configured tool-call format. "
    "function.arguments must be a valid JSON object string with double-quoted keys and values."
)


def format_validation_feedback_message(validation: Any, prompt: Optional[str] = None) -> str:
    """Render response-validation issues as a user message the model can act on."""
    lines = [str(prompt or DEFAULT_VALIDATION_FEEDBACK_PROMPT).strip(), "", "Validation issues:"]
    issues = getattr(validation, "issues", None)
    if issues is None and isinstance(validation, dict):
        issues = validation.get("issues")
    rendered = 0
    for issue in issues or []:
        level = getattr(issue, "level", None)
        message = getattr(issue, "message", None)
        if isinstance(issue, dict):
            level = issue.get("level", level)
            message = issue.get("message", message)
        if message is None:
            message = str(issue)
        lines.append(f"- {str(level or 'ERROR').upper()}: {message}")
        rendered += 1
    if not rendered:
        lines.append("- ERROR: response did not pass validation")
    return "\n".join(lines)


FOLLOWS_USER = "user"
FOLLOWS_LOAD = "load"
FOLLOWS_RESULT = "result"
FOLLOWS_ERROR = "error"


def _follows_detail(follows: Optional[str], session: Any, loader_name: str) -> Optional[str]:
    """What kind of message a step answered: ``user``, ``load``, ``result`` or ``error``.

    For a step after tool results, it looks at the previous live step's calls:
    any call that did not complete makes it ``error``, only loader calls
    ``load``, anything else ``result``.
    """
    if follows != "tool":
        return FOLLOWS_USER if follows == "user" else follows
    steps = getattr(session, "steps", None) or []
    executed = list(getattr(steps[-1], "executed_tools", None) or []) if steps else []
    if any(getattr(call, "status", "ok") != "ok" for call in executed):
        return FOLLOWS_ERROR
    if executed and all(getattr(call, "name", None) == loader_name for call in executed):
        return FOLLOWS_LOAD
    return FOLLOWS_RESULT


def _native_assistant_message(message: Any, *, resend_reasoning: bool = False) -> Dict[str, Any]:
    """The assistant turn as a native chat message (tool_list delivery).

    ``reasoning_content`` is kept only with ``resend_reasoning``.
    """
    if not isinstance(message, Mapping):
        return {"role": "assistant", "content": str(message)}
    native: Dict[str, Any] = {"role": "assistant", "content": message.get("content")}
    if resend_reasoning and isinstance(message.get("reasoning_content"), str):
        native["reasoning_content"] = message["reasoning_content"]
    tool_calls = [call for call in (message.get("tool_calls") or []) if isinstance(call, Mapping)]
    if tool_calls:
        native["tool_calls"] = [
            {
                "id": call.get("id"),
                "type": call.get("type") or "function",
                "function": {
                    "name": (call.get("function") or {}).get("name"),
                    "arguments": (call.get("function") or {}).get("arguments"),
                },
            }
            for call in tool_calls
        ]
    return native


def _native_tool_messages(message: Any, executions: Sequence[Any]) -> List[Dict[str, Any]]:
    """One tool-role message per native tool call, in call order (tool_list delivery)."""
    calls = [call for call in ((message or {}).get("tool_calls") or []) if isinstance(call, Mapping)] if isinstance(message, Mapping) else []
    if len(calls) != len(executions):
        raise ValueError(
            "tool_loading delivery 'tool_list' needs one executed call per native tool call "
            f"(got {len(calls)} tool_calls and {len(executions)} executed calls); use a native "
            "tool_call_format without a wrapper"
        )
    return [
        {"role": "tool", "tool_call_id": call.get("id"), "content": tool_message_content(execution)}
        for call, execution in zip(calls, executions)
    ]


def _validation_passed(validation: Any) -> bool:
    if validation is None:
        return False
    passed = getattr(validation, "passed", None)
    if passed is not None:
        return bool(passed)
    if isinstance(validation, dict):
        return bool(validation.get("passed"))
    return False


def _response_has_tool_calls(validation: Any, response_message: Any) -> bool:
    tool_calls = getattr(validation, "tool_calls", None)
    if tool_calls is None and isinstance(validation, dict):
        tool_calls = validation.get("tool_calls")
    if tool_calls is not None:
        return bool(tool_calls)
    if isinstance(response_message, dict):
        return bool(response_message.get("tool_calls"))
    return False


def _replay_history(
    *,
    messages: List[Dict[str, Any]],
    trace: List[Dict[str, Any]],
    history: Sequence[Mapping[str, Any]],
    session: EnvironmentSession,
    stringify: Callable[[Any], str],
    tool_result_format: str,
    native: bool = False,
) -> "tuple[List[Dict[str, Any]], List[Dict[str, Any]]]":
    """Insert replayed earlier turns after the leading system messages.

    ``native`` (tool_list delivery): earlier tool-call turns stay native
    assistant messages, each call followed by a ``tool`` message with its
    ``tool_call_id`` and the same compact answer a live call gets, so the
    history reads exactly as a deployed harness would have recorded it.
    """
    lead = 0
    while lead < len(messages) and messages[lead].get("role") == "system":
        lead += 1
    new_messages = messages[:lead]
    new_trace = trace[:lead]
    for step in history:
        if step["role"] == "user":
            new_messages.append({"role": "user", "content": step["content"]})
            new_trace.append({"role": "user", "kind": TRACE_HISTORY_USER, "content": step["content"]})
            continue
        message = dict(step["message"])
        text = stringify(message)
        if native:
            new_messages.append(_native_assistant_message(message))
            new_trace.append({"role": "assistant", "kind": TRACE_HISTORY_ASSISTANT, "content": text, "raw": message})
            if not message.get("tool_calls"):
                continue
            executed = session.execute_history_response(message)
            for tool_message in _native_tool_messages(message, executed.executed_tools):
                new_messages.append(tool_message)
                new_trace.append(
                    {
                        "role": "tool",
                        "kind": TRACE_HISTORY_TOOL_RESULT,
                        "tool_call_id": tool_message["tool_call_id"],
                        "content": tool_message["content"],
                    }
                )
            continue
        new_messages.append({"role": "assistant", "content": text})
        new_trace.append({"role": "assistant", "kind": TRACE_HISTORY_ASSISTANT, "content": text, "raw": message})
        follow = replay_history_step(session, message, tool_result_format)
        for position, item in enumerate(follow):
            new_messages.append(item)
            kind = TRACE_HISTORY_TOOL_FEEDBACK if position == 0 else TRACE_HISTORY_TOOL_CONTEXT
            new_trace.append({"role": item["role"], "kind": kind, "content": item["content"]})
    return new_messages + messages[lead:], new_trace + trace[lead:]


def _final_reply_and_sources(
    messages: Sequence[Mapping[str, Any]],
    final_response: Any,
    *,
    validation_ok: bool,
) -> "tuple[Optional[str], List[str]]":
    """The episode's final text reply (``None`` unless it ended on one) and its sources.

    Sources are every system, user and tool message text the model was shown;
    the model's own assistant turns never ground its claims.
    """
    sources = [
        str(message.get("content"))
        for message in messages
        if message.get("role") in {"system", "user", "tool"} and isinstance(message.get("content"), str)
    ]
    if not validation_ok or _response_has_tool_calls(None, final_response):
        return None, sources
    text = strip_reasoning(_extract_text_content(final_response)).strip()
    return (text or None), sources


def _messages_to_trace(messages: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    trace: List[Dict[str, Any]] = []
    for index, message in enumerate(messages, start=1):
        trace.append(
            {
                "index": index,
                "role": str(message.get("role", "")),
                "kind": "prompt_message",
                "content": message.get("content"),
            }
        )
    return trace


def _default_stringify_response(response: Any) -> str:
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
        return "\n\n".join(parts).strip() or str(response)
    return str(response)


def _extract_text_content(response: Any) -> str:
    if isinstance(response, str):
        return response
    if isinstance(response, dict):
        content = response.get("content")
        return content if isinstance(content, str) else ""
    return str(response or "")


def _validation_to_dict(validation: Any) -> Dict[str, Any]:
    if validation is None:
        return {}
    if hasattr(validation, "to_dict"):
        return validation.to_dict()
    if isinstance(validation, dict):
        return dict(validation)
    return {"value": str(validation)}


def _run_turn_judge(
    *,
    judge_turn: Optional[Callable[[Dict[str, Any]], AgenticJudgeResult]],
    judge_trace: List[Dict[str, Any]],
    messages: Sequence[Mapping[str, Any]],
    response: AgenticModelResponse,
    validation: Any,
    environment_step: Any,
    turn_index: int,
    environment_preview: Any,
    tool_feedback: Optional[str],
) -> Optional[AgenticJudgeResult]:
    if judge_turn is None:
        return None
    payload = {
        "messages": [dict(message) for message in messages],
        "response_message": response.message,
        "response_raw": response.raw,
        "response_latency_s": response.latency_s,
        "validation": _validation_to_dict(validation),
        "environment_step": environment_step.to_dict() if hasattr(environment_step, "to_dict") else environment_step,
        "environment_preview": environment_preview.to_dict() if hasattr(environment_preview, "to_dict") else environment_preview,
        "tool_feedback": tool_feedback,
        "turn_index": turn_index,
    }
    result = judge_turn(payload)
    if result is not None:
        judge_trace.append({"turn_index": turn_index, **result.to_dict()})
    return result


def _detect_stuck_episode(
    steps,
    *,
    repeat_limit: int,
    no_progress_window: int,
) -> Optional[str]:
    if not steps:
        return None

    repeat_limit = max(int(repeat_limit or 0), 2)
    no_progress_window = max(int(no_progress_window or 0), 2)

    tail = steps[-repeat_limit:]
    if len(tail) == repeat_limit:
        first = tail[0]
        if (
            first.issue_signature
            and all(step.issue_signature == first.issue_signature for step in tail)
            and all(step.action_signature == first.action_signature for step in tail)
            and all(not step.state_changed for step in tail)
            and all(any(issue.level.lower() == "error" for issue in step.issues) for step in tail)
        ):
            return "stuck_repeated_failure"

    window = steps[-no_progress_window:]
    if (
        len(window) == no_progress_window
        and all(not step.state_changed for step in window)
        and all(step.executed_tools for step in window)
        and any(any(issue.level.lower() == "error" for issue in step.issues) for step in window)
    ):
        return "stuck_no_progress"

    return None
