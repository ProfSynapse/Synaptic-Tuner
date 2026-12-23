"""SynthChat Agentic Episode - Multi-turn agentic episode generation.

Location: SynthChat/agentic/episode.py
Purpose: Generate multi-turn agentic rollouts using the shared environment
         episode runner. Builds turn judges, handles loop responses, and
         validates agentic assistant responses.
Usage: Called by SynthChatGenerator._generate_agentic_episode in generator.py
       when a scenario is configured for environment-backed agentic execution.
"""

import hashlib
import json
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Mapping, Tuple

from ..judge_rubrics import RubricSource, build_rubric_judge
from ..review import render_transcript
from ..schemas.tool_response_schema import build_tool_generation_prompt
from ..template_utils import _make_json_safe, environment_for_prompt
from ..checks import run_checks, without_checks
from ..tries import with_private_text
from .thinking import ThinkingLimit, check_thinking, thinking_settings
from .harness_review import HarnessReviewConfig, build_harnessed_respond, build_review_schema

try:
    from shared.agentic_judge import AgenticTurnJudge
    from shared.agentic_loop import AgenticModelResponse, run_environment_episode
    from shared.environments.history import parse_history
    from Evaluator.schema_validator import validate_assistant_response
except ImportError:
    AgenticTurnJudge = None
    AgenticModelResponse = None
    run_environment_episode = None
    parse_history = None
    validate_assistant_response = None


# Python reads, copies and writes nested data level by level and gives up near 1,000 levels:
# the judge's prompt, a check or the output file would then stop the whole run. No real tool
# call comes near this.
MAX_REPLY_DEPTH = 500
# What a call puts around its arguments: the list of calls, the call and its function.
_LEVELS_AROUND_ARGUMENTS = 3


def nested_too_deeply(value: Any, limit: int = MAX_REPLY_DEPTH) -> bool:
    """Whether objects and lists are nested deeper than ``limit`` in a value that was read.

    Counted in a loop, so the count itself can't run out of levels. Text is one value,
    whatever brackets it holds.
    """
    waiting = [(value, 0)]
    while waiting:
        item, depth = waiting.pop()
        if isinstance(item, (Mapping, list, tuple)):
            if depth >= limit:
                return True
            waiting.extend((child, depth + 1) for child in (item.values() if isinstance(item, Mapping) else item))
    return False


def arguments_too_deep(arguments: Any) -> bool:
    """Whether a call's arguments, as JSON text or already read, are nested too deeply."""
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except json.JSONDecodeError:
            return False  # No JSON. Another check says so.
        except RecursionError:
            return True  # Deeper than Python can read.
    return nested_too_deeply(arguments)


def _keep_as_text(holder: Dict[str, Any], key: str) -> None:
    """Leave a value that is too deep in the example as JSON text: Python can't copy or write it as an object."""
    if not isinstance(holder[key], str):
        holder[key] = json.dumps(holder[key], ensure_ascii=False)


def _refuse_deep_values(message: Dict[str, Any]) -> bool:
    """Whether a reply holds a value nested too deeply. Each one is left there as JSON text."""
    found = False
    calls = message.get("tool_calls")
    for call in calls if isinstance(calls, list) else []:
        for holder in (call, call.get("function") if isinstance(call, dict) else None):
            if isinstance(holder, dict) and arguments_too_deep(holder.get("arguments")):
                _keep_as_text(holder, "arguments")
                found = True
    for key in list(message):
        if nested_too_deeply(message[key], MAX_REPLY_DEPTH + _LEVELS_AROUND_ARGUMENTS):
            _keep_as_text(message, key)
            found = True
    return found


def _too_deep(what: str) -> Dict[str, Any]:
    issue = {"level": "error", "message": f"{what} nested deeper than {MAX_REPLY_DEPTH} levels"}
    return {"passed": False, "issues": [issue], "tool_calls": []}


def validate_agentic_synthchat_response(message: Any):
    """Validate a synthetic loop response structurally, without eval-context ID checks."""
    if isinstance(message, dict) and _refuse_deep_values(message):
        return _too_deep("the reply is")
    try:
        return validate_assistant_response(message, None)
    except RecursionError:
        # JSON kept as text somewhere else in the reply, deeper than Python can read.
        return _too_deep("the reply is")


def build_turn_judge_template_vars(
    *,
    scenario_key: str,
    scenario: Dict[str, Any],
    assistant_prompt: str,
    system_context: Dict[str, Any],
    task_context: Dict[str, Any],
    hard_requirements: List[Dict[str, Any]],
    quality_rubric: List[str],
    turn_payload: Dict[str, Any],
) -> Dict[str, str]:
    """Build the template variable dict for a turn-level judge prompt."""
    messages = turn_payload.get("messages") or []
    safe_scenario = _make_json_safe(without_checks(scenario or {}))
    safe_system_context = _make_json_safe(system_context or {})
    safe_task_context = _make_json_safe(task_context or {})
    safe_hard_requirements = _make_json_safe(hard_requirements or [])
    safe_quality_rubric = _make_json_safe(quality_rubric or [])
    safe_turn_payload = _make_json_safe(turn_payload or {})
    latest_user = ""
    for message in reversed(messages):
        if str(message.get("role", "")).strip() == "user":
            latest_user = str(message.get("content") or "")
            break
    return {
        "scenario_key": scenario_key,
        "assistant_prompt": assistant_prompt,
        "scenario_json": json.dumps(safe_scenario, ensure_ascii=False, indent=2),
        "system_context_json": json.dumps(safe_system_context, ensure_ascii=False, indent=2),
        "task_context_json": json.dumps(safe_task_context, ensure_ascii=False, indent=2),
        "hard_requirements_json": json.dumps(safe_hard_requirements, ensure_ascii=False, indent=2),
        "quality_rubric_json": json.dumps(safe_quality_rubric, ensure_ascii=False, indent=2),
        "messages_json": json.dumps(_make_json_safe(messages), ensure_ascii=False, indent=2),
        "latest_user_message": latest_user,
        "assistant_response_json": json.dumps(safe_turn_payload.get("response_message"), ensure_ascii=False, indent=2),
        "validation_json": json.dumps(safe_turn_payload.get("validation") or {}, ensure_ascii=False, indent=2),
        "environment_step_json": json.dumps(safe_turn_payload.get("environment_step") or {}, ensure_ascii=False, indent=2),
        "environment_preview_json": json.dumps(
            environment_for_prompt(safe_turn_payload.get("environment_preview")), ensure_ascii=False, indent=2
        ),
        "tool_feedback": str(safe_turn_payload.get("tool_feedback") or ""),
        "turn_index": str(turn_payload.get("turn_index") or ""),
        # Tool-loading summary so far (loaded groups, counts per kind, events);
        # "{}" when the scenario does not use tool loading.
        "tool_loading_json": json.dumps(
            (safe_turn_payload.get("environment_preview") or {}).get("tool_loading") or {},
            ensure_ascii=False,
            indent=2,
        ),
    }


def build_rubric_turn_vars(template_vars: Dict[str, str], turn_payload: Dict[str, Any]) -> Dict[str, str]:
    """A turn judge's variables plus the two compact ones the final judge has.

    One rubric can then serve both judges.
    """
    messages = [message for message in turn_payload.get("messages") or [] if isinstance(message, Mapping)]
    preview = turn_payload.get("environment_preview") or {}
    return {
        **template_vars,
        "transcript": render_transcript([{**message, "raw": dict(message)} for message in messages]),
        "environment_issues_json": json.dumps(_make_json_safe(preview.get("issues") or []), ensure_ascii=False, indent=2),
    }


def build_turn_judge(
    *,
    scenario_key: str,
    scenario: Dict[str, Any],
    assistant_prompt: str,
    system_context: Dict[str, Any],
    task_context: Dict[str, Any],
    hard_requirements: List[Dict[str, Any]],
    quality_rubric: List[str],
    judge_config: Dict[str, Any],
    llm_client: Any,
    get_stage_llm_clients: Callable,
    logger: Any = None,
    load_rubric: Optional[RubricSource] = None,
):
    """Build a turn-level judge callback for use in agentic episode runs."""
    if AgenticTurnJudge is None or not judge_config:
        return None
    names_rubric = "rubric" in judge_config
    if names_rubric:
        judge = build_rubric_judge(judge_config, load_rubric, get_stage_llm_clients(judge_config))
        if judge is None:
            return None
    else:
        if not bool(judge_config.get("enabled")):
            return None
        prompt_template = str(judge_config.get("prompt") or "").strip()
        if not prompt_template:
            return None
        judge = AgenticTurnJudge(
            llm_client=llm_client,
            llm_clients=get_stage_llm_clients(judge_config),
            prompt_template=prompt_template,
            system_prompt=judge_config.get("system"),
            output_schema=judge_config.get("output_schema"),
            temperature=float(judge_config.get("temperature", 0.2) or 0.2),
            max_tokens=judge_config.get("max_tokens"),
            max_retries=int(judge_config.get("max_retries", 3) or 3),
        )

    def run_judge(turn_payload: Dict[str, Any]):
        template_vars = build_turn_judge_template_vars(
            scenario_key=scenario_key,
            scenario=scenario,
            assistant_prompt=assistant_prompt,
            system_context=system_context,
            task_context=task_context,
            hard_requirements=hard_requirements,
            quality_rubric=quality_rubric,
            turn_payload=turn_payload,
        )
        if names_rubric:
            template_vars = build_rubric_turn_vars(template_vars, turn_payload)
        result = judge.judge(template_vars)
        if logger:
            logger.info(
                f"[{scenario_key}] turn_judge done "
                f"(turn={turn_payload.get('turn_index')} passed={result.passed} "
                f"hard_failure={result.hard_failure} stop={result.should_stop})"
            )
        return result

    return run_judge


NATIVE_MODE = "native"


class NativeTeacher:
    """The teacher answers natively, seeing exactly what a deployed model sees.

    Used with ``assistant_generation.mode: native`` and tool-loading
    ``delivery: tool_list``. Each request carries the episode's messages and
    the tool list in force, ``tool_choice: auto``, and nothing else: no
    response schema, no teacher instructions, no final-text request.
    ``teacher_guidance`` is the one opt-in exception: text added to the
    system message of every request the teacher is sent (for example how
    replies should sound before the application sends such an instruction
    itself). It is never part of the episode's messages, its trace or its
    training rows; the summary records its SHA-256 so rows show it was used. The
    server's separated reasoning is kept on the assistant message as
    ``reasoning_content`` (with ``reasoning_tokens`` when reported).
    Malformed native calls (arguments that are not a JSON object) are
    rejected and counted, never repaired. So are replies cut off at the
    token limit (``finish_reason: length``): half a thought or half an
    answer must never become a training target. ``thinking`` (see thinking.py)
    is sent with every request; a reply that shows that the server ignores it
    is rejected and counted too.
    """

    def __init__(self, client: Any, config: Mapping[str, Any]):
        self.client = client
        self.temperature = float(config.get("temperature", 0.7))
        self.max_tokens = int(config.get("max_tokens", 4096))
        self.resend_reasoning = bool(config.get("resend_reasoning", False))
        guidance = config.get("teacher_guidance")
        if guidance is not None and (not isinstance(guidance, str) or not guidance.strip()):
            raise ValueError("assistant_generation.teacher_guidance must be a non-empty string")
        self.teacher_guidance: Optional[str] = guidance.strip() if isinstance(guidance, str) else None
        # One retry's private feedback (see SynthChat/tries.py); saved in metadata.tries, never in rows.
        self.try_feedback: Optional[str] = None
        settings = thinking_settings({"assistant_generation": config})
        self.thinking = None if settings is None else ThinkingLimit(settings, client)
        self.invalid_calls = 0
        self.truncated_replies = 0
        self.steps = 0
        self._last_finish_reason: Optional[str] = None

    @classmethod
    def from_scenario(
        cls,
        scenario: Mapping[str, Any],
        environment_config: Mapping[str, Any],
        get_stage_llm_clients: Callable,
    ) -> Optional["NativeTeacher"]:
        config = scenario.get("assistant_generation") if isinstance(scenario.get("assistant_generation"), dict) else {}
        if config.get("mode") != NATIVE_MODE:
            return None
        tool_loading = environment_config.get("tool_loading") if isinstance(environment_config, Mapping) else None
        presentation = (tool_loading or {}).get("presentation") or {}
        if not isinstance(tool_loading, Mapping) or presentation.get("delivery") != "tool_list":
            raise ValueError("assistant_generation.mode 'native' needs tool_loading.presentation.delivery 'tool_list'")
        clients = get_stage_llm_clients(config)
        client = clients[0] if clients else None
        if client is None or not hasattr(client, "native_tool_chat"):
            raise ValueError(
                "assistant_generation.mode 'native' needs a provider with native tool calling "
                "(native_tool_chat); the configured provider has none"
            )
        check_thinking(scenario, lambda _: [client])
        return cls(client, config)

    def respond_with(self, session_ref: Callable[[], Any]) -> Callable:
        def respond(messages, turn_index):
            session = session_ref()
            tools = session.tool_loading.tool_list()
            started = time.time()
            reply = self.client.native_tool_chat(
                messages=self._teacher_view(messages),
                tools=tools,
                temperature=self.temperature,
                max_tokens=self.max_tokens,
                tool_choice="auto",
                **({} if self.thinking is None else {"thinking": self.thinking.settings}),
            )
            self.steps += 1
            self._last_finish_reason = reply.get("finish_reason")
            message: Dict[str, Any] = {
                "role": "assistant",
                "content": reply.get("content") if isinstance(reply.get("content"), str) and reply.get("content") else None,
                "reasoning_content": reply.get("reasoning_content") or "",
            }
            if reply.get("reasoning_tokens") is not None:
                message["reasoning_tokens"] = reply["reasoning_tokens"]
            if reply.get("tool_calls"):
                message["tool_calls"] = reply["tool_calls"]
            return AgenticModelResponse(message=message, raw={"message": message}, latency_s=time.time() - started)

        return respond

    def _teacher_view(self, messages: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
        """The messages as sent: copies, with the guidance after the first system message's text."""
        sent = [dict(message) for message in messages]
        guidance = "\n\n".join(text for text in (self.teacher_guidance, self.try_feedback) if text)
        if not guidance:
            return sent
        for message in sent:
            if message.get("role") == "system" and isinstance(message.get("content"), str):
                message["content"] = f"{message['content']}\n\n{guidance}"
                return sent
        return [{"role": "system", "content": guidance}, *sent]

    def validate(self, message: Any) -> Dict[str, Any]:
        if self._last_finish_reason == "length":
            self.truncated_replies += 1
            return {
                "passed": False,
                "issues": [{"level": "error", "message": "native reply cut off at the token limit (finish_reason: length)"}],
                "tool_calls": [],
            }
        ignored = None if self.thinking is None else self.thinking.problem(message)
        if ignored:
            issue = {"level": "error", "message": f"the server ignores assistant_generation.thinking: {ignored}"}
            return {"passed": False, "issues": [issue], "tool_calls": []}
        problems = []
        for call in (message or {}).get("tool_calls") or []:
            function = call.get("function") if isinstance(call, Mapping) else None
            name = (function or {}).get("name")
            arguments = (function or {}).get("arguments")
            if arguments_too_deep(arguments):
                # The model's mistake for this try, like arguments that are no JSON.
                _keep_as_text(function, "arguments")
                problems.append(f"malformed native tool call: {name!r} has arguments nested deeper than {MAX_REPLY_DEPTH} levels")
                continue
            try:
                parsed = json.loads(arguments) if isinstance(arguments, str) else arguments
            except json.JSONDecodeError:
                parsed = None
            if not isinstance(name, str) or not name or not isinstance(parsed, dict):
                problems.append(f"malformed native tool call: {name!r}")
        if problems:
            self.invalid_calls += len(problems)
            return {"passed": False, "issues": [{"level": "error", "message": problem} for problem in problems], "tool_calls": []}
        return {"passed": True, "issues": [], "tool_calls": list((message or {}).get("tool_calls") or [])}

    def summary(self) -> Dict[str, Any]:
        summary: Dict[str, Any] = {
            "steps": self.steps,
            "invalid_calls": self.invalid_calls,
            "truncated_replies": self.truncated_replies,
            "resend_reasoning": self.resend_reasoning,
        }
        if self.thinking is not None:
            summary["thinking"] = self.thinking.summary()
        if self.teacher_guidance is not None:
            summary["teacher_guidance_sha256"] = hashlib.sha256(self.teacher_guidance.encode("utf-8")).hexdigest()
        return summary


def synthchat_loop_response(
    *,
    scenario: Dict[str, Any],
    system_context: Dict[str, Any],
    messages: Sequence[Mapping[str, Any]],
    assistant_prompt: str,
    randomize_params: bool,
    scenario_key: str,
    turn_index: int,
    thinking_content: Optional[str],
    build_loop_assistant_context: Callable,
    generate_assistant_response: Callable,
    parse_response: Callable,
    callable_tools: Optional[List[str]] = None,
    tool_specs: Optional[List[Dict[str, Any]]] = None,
) -> Any:
    """Generate one assistant turn for a shared agentic episode.

    ``callable_tools`` (tool-loading episodes) limits the tools named in the
    structured-generation prompt to those callable at this turn.
    """
    assistant_context = build_loop_assistant_context(list(messages))
    if thinking_content:
        assistant_context = f"{assistant_context}\n\nYour prior thinking:\n{thinking_content}"

    trace_label = f"{scenario_key}:assistant_turn_{turn_index}"
    extra: Dict[str, Any] = {} if callable_tools is None else {"callable_tools": list(callable_tools)}
    if tool_specs is not None:
        extra["tool_specs"] = list(tool_specs)
    assistant_content = generate_assistant_response(
        scenario=scenario,
        system_context=system_context,
        assistant_context=assistant_context,
        assistant_prompt=assistant_prompt,
        randomize_params=randomize_params,
        trace_label=trace_label,
        **extra,
    )
    assistant_msg = parse_response(assistant_content, scenario)
    if thinking_content and assistant_msg.get("tool_calls"):
        assistant_msg["content"] = f"<thinking>{thinking_content}</thinking>"
    return AgenticModelResponse(
        message=assistant_msg,
        raw={"message": assistant_msg},
        latency_s=0.0,
    )


def generate_agentic_episode(
    *,
    scenario_key: str,
    scenario: Dict[str, Any],
    example: Dict[str, Any],
    assistant_prompt: str,
    randomize_params: bool,
    resolved_system_context: Dict[str, Any],
    resolved_environment_config: Dict[str, Any],
    resolved_task_context: Dict[str, Any],
    hard_requirements: List[Dict[str, Any]],
    quality_rubric: List[str],
    thinking_content: Optional[str],
    stage_failures: List[str],
    environment_validator: Any,
    llm_client: Any,
    get_stage_llm_clients: Callable,
    log_stage: Callable,
    build_loop_assistant_context: Callable,
    generate_assistant_response: Callable,
    parse_response: Callable,
    stringify_response: Callable,
    resolve_tool_response_contract: Optional[Callable] = None,
    call_llm_structured: Optional[Callable] = None,
    logger: Any = None,
    load_rubric: Optional[RubricSource] = None,
    private_text: Optional[str] = None,
    checks: Sequence[Mapping[str, Any]] = (),
) -> Tuple[Dict[str, Any], Dict[str, Any], Optional[Dict[str, Any]]]:
    """Generate a multi-turn agentic rollout using the shared episode runner.

    With ``harness_review.enabled`` the configured student model proposes each
    turn and a reviewing agent passes or replaces it before execution.
    """
    loop_cfg = resolved_environment_config.get("loop") if isinstance(resolved_environment_config, dict) else {}
    max_turns = int(loop_cfg.get("max_turns", 6) or 6)
    max_tool_steps = int(loop_cfg.get("max_tool_steps", resolved_environment_config.get("max_steps", 0)) or 0)
    stop_on_text_response = bool(loop_cfg.get("stop_on_text_response", True))
    stop_on_environment_pass = bool(loop_cfg.get("stop_on_environment_pass", False))
    require_final_text_after_pass = bool(
        loop_cfg.get("require_final_text_after_pass", loop_cfg.get("require_final_text", False))
    )
    final_text_prompt = loop_cfg.get("final_text_prompt")
    continue_on_validation_error = bool(loop_cfg.get("continue_on_validation_error", False))
    max_validation_retries = int(loop_cfg.get("max_validation_retries", 2) or 0)
    validation_feedback_prompt = loop_cfg.get("validation_feedback_prompt")
    continue_on_execution_error = bool(
        loop_cfg.get("continue_on_execution_error", str(loop_cfg.get("mode", "strict")).strip().lower() == "agentic")
    )
    stuck_repeat_limit = int(loop_cfg.get("stuck_repeat_limit", 2) or 2)
    no_progress_window = int(loop_cfg.get("no_progress_window", 3) or 3)
    tool_result_format = str(loop_cfg.get("tool_result_format", "json") or "json")
    judge_cfg = scenario.get("judge") if isinstance(scenario.get("judge"), dict) else {}
    in_loop_judge_cfg = judge_cfg.get("in_loop") if isinstance(judge_cfg.get("in_loop"), dict) else {}
    judge_feedback_visible_to_model = bool(in_loop_judge_cfg.get("feedback_visible_to_model", False))
    judge_stop_on_hard_failure = bool(in_loop_judge_cfg.get("stop_on_hard_failure", False))
    turn_judge = build_turn_judge(
        scenario_key=scenario_key,
        scenario=scenario,
        assistant_prompt=assistant_prompt,
        system_context=resolved_system_context,
        task_context=resolved_task_context,
        hard_requirements=hard_requirements,
        quality_rubric=quality_rubric,
        judge_config=in_loop_judge_cfg,
        llm_client=llm_client,
        get_stage_llm_clients=get_stage_llm_clients,
        logger=logger,
        load_rubric=load_rubric,
    )

    system_prompt_text = ""
    for msg in example["conversations"]:
        if msg.get("role") == "system":
            system_prompt_text = msg.get("content") or ""
            break

    session = None

    def callable_tools_now() -> Optional[List[str]]:
        tool_loading = getattr(session, "tool_loading", None)
        return None if tool_loading is None else tool_loading.callable_tools()

    def tool_specs_now() -> Optional[List[Dict[str, Any]]]:
        # delivery: tool_list puts no schemas in messages, so the generating
        # model gets the request's current tool list in its own prompt.
        tool_loading = getattr(session, "tool_loading", None)
        return None if tool_loading is None else tool_loading.tool_list()

    def teacher_respond(messages, turn_index):
        return synthchat_loop_response(
            scenario=scenario,
            system_context=resolved_system_context,
            messages=messages,
            assistant_prompt=with_private_text(assistant_prompt, private_text),
            randomize_params=randomize_params,
            scenario_key=scenario_key,
            turn_index=turn_index,
            thinking_content=thinking_content,
            build_loop_assistant_context=build_loop_assistant_context,
            generate_assistant_response=generate_assistant_response,
            parse_response=parse_response,
            callable_tools=callable_tools_now(),
            tool_specs=tool_specs_now(),
        )

    respond = teacher_respond
    validate = validate_agentic_synthchat_response
    native = NativeTeacher.from_scenario(scenario, resolved_environment_config, get_stage_llm_clients)
    if native is not None:
        native.try_feedback = private_text
        respond = native.respond_with(lambda: session)
        validate = native.validate
    review_state = None
    review_config = None
    harness_cfg = scenario.get("harness_review")
    if native is not None and isinstance(harness_cfg, dict) and harness_cfg.get("enabled"):
        raise ValueError("assistant_generation.mode 'native' does not support harness_review yet")
    if isinstance(harness_cfg, dict) and harness_cfg.get("enabled"):
        respond, review_state, review_config = _build_review_respond(
            harness_cfg=harness_cfg,
            scenario_key=scenario_key,
            scenario=scenario,
            resolved_system_context=resolved_system_context,
            randomize_params=randomize_params,
            get_stage_llm_clients=get_stage_llm_clients,
            build_loop_assistant_context=build_loop_assistant_context,
            generate_assistant_response=generate_assistant_response,
            parse_response=parse_response,
            stringify_response=stringify_response,
            resolve_tool_response_contract=resolve_tool_response_contract,
            call_llm_structured=call_llm_structured,
            logger=logger,
            callable_tools=callable_tools_now,
            private_text=private_text,
        )

    session = environment_validator.start_session(
        system_prompt=system_prompt_text,
        environment_config=resolved_environment_config,
    )
    try:
        log_stage(scenario_key, "assistant_loop", "start")
        episode = run_environment_episode(
            initial_messages=example["conversations"],
            session=session,
            respond=respond,
            validate=validate,
            max_turns=max_turns,
            max_tool_steps=max_tool_steps,
            stop_on_text_response=stop_on_text_response,
            stop_on_environment_pass=stop_on_environment_pass,
            continue_on_execution_error=continue_on_execution_error,
            stuck_repeat_limit=stuck_repeat_limit,
            no_progress_window=no_progress_window,
            tool_result_format=tool_result_format,
            expected_tools=scenario.get("expected_tools") or ([scenario.get("tool")] if scenario.get("tool") else None),
            require_expected_tools=bool(resolved_environment_config.get("require_expected_tools")),
            stringify_response=stringify_response,
            judge_turn=turn_judge,
            judge_feedback_visible_to_model=judge_feedback_visible_to_model,
            judge_stop_on_hard_failure=judge_stop_on_hard_failure,
            require_final_text_after_pass=require_final_text_after_pass,
            final_text_prompt=final_text_prompt,
            continue_on_validation_error=continue_on_validation_error,
            max_validation_retries=max_validation_retries,
            validation_feedback_prompt=validation_feedback_prompt,
            history=parse_history(resolved_environment_config),
            native_inputs_only=native is not None,
            resend_reasoning=bool(native is not None and native.resend_reasoning),
        )
        check_results = run_checks(checks, session)
    finally:
        session.close()

    if not episode.environment_result.passed:
        stage_failures.append("environment")
    if review_state is not None and review_state.failed:
        stage_failures.append("harness_review")

    if episode.stop_reason in {
        "schema_validation_failed",
        "final_text_tool_calls_emitted",
        "final_text_missing",
        "judge_hard_failure",
        "judge_requested_stop",
    }:
        stage_failures.append("response")

    example["conversations"] = [dict(message) for message in episode.messages]
    example["conversation_trace"] = episode.conversation_trace
    final_response = episode.final_response if isinstance(episode.final_response, dict) else {"role": "assistant", "content": str(episode.final_response or "")}
    log_stage(
        scenario_key,
        "assistant_loop",
        "done",
        extra=f"turns={len(episode.turns)} stop={episode.stop_reason}",
    )
    environment_trace = episode.environment_result.to_dict()
    environment_trace["final_text_required"] = episode.final_text_required
    environment_trace["final_text_satisfied"] = episode.final_text_satisfied
    environment_trace["validation_retries"] = episode.validation_retries
    if native is not None:
        environment_trace["native_teacher"] = native.summary()
        if native.thinking is not None and native.thinking.problems:
            stage_failures.append("native_thinking_settings_ignored")
        if native.thinking is not None and native.thinking.steps_over_limit:
            # Found at the end and not at the step: the answer is finished and kept, but it is no pass.
            stage_failures.append("native_thinking_over_limit")
            log_stage(scenario_key, "thinking", "over the limit, or several thoughts in one reply", extra=f"steps={native.thinking.steps_over_limit}")
        if native.invalid_calls:
            stage_failures.append("native_call_invalid")
        if native.truncated_replies:
            stage_failures.append("native_reply_truncated")
    if review_state is not None:
        environment_trace["harness_review"] = review_state.summary(review_config.replace_budget)
    return final_response, example, {
        **environment_trace,
        "judge_trace": list(episode.judge_trace),
        # Not part of the environment's result: the caller takes it out before any judge reads that.
        "checks": check_results,
    }


def _build_review_respond(
    *,
    harness_cfg: Dict[str, Any],
    scenario_key: str,
    scenario: Dict[str, Any],
    resolved_system_context: Dict[str, Any],
    randomize_params: bool,
    get_stage_llm_clients: Callable,
    build_loop_assistant_context: Callable,
    generate_assistant_response: Callable,
    parse_response: Callable,
    stringify_response: Callable,
    resolve_tool_response_contract: Optional[Callable],
    call_llm_structured: Optional[Callable],
    logger: Any = None,
    callable_tools: Optional[Callable[[], Optional[List[str]]]] = None,
    private_text: Optional[str] = None,
):
    """Build a student->reviewer respond callable for a harness-reviewed episode."""
    if resolve_tool_response_contract is None or call_llm_structured is None:
        raise ValueError("harness_review requires tool-response contract and structured-call hooks")
    config = HarnessReviewConfig.from_scenario(harness_cfg)
    student_scenario = {**scenario, "assistant_generation": config.student}
    contract = resolve_tool_response_contract(student_scenario, resolved_system_context)
    action_space = build_tool_generation_prompt(
        format_config=contract["format_config"],
        base_prompt="",
        allowed_tools=contract["allowed_tools"],
    ).strip()
    review_schema = build_review_schema(contract["schema"])
    reviewer_clients = get_stage_llm_clients(config.reviewer)

    def student_respond(messages, turn_index):
        return synthchat_loop_response(
            scenario=student_scenario,
            system_context=resolved_system_context,
            messages=messages,
            assistant_prompt=with_private_text(str(config.student["prompt"]), private_text),
            randomize_params=randomize_params,
            scenario_key=f"{scenario_key}:student",
            turn_index=turn_index,
            thinking_content=None,
            build_loop_assistant_context=build_loop_assistant_context,
            generate_assistant_response=generate_assistant_response,
            parse_response=parse_response,
            callable_tools=None if callable_tools is None else callable_tools(),
        )

    def review(prompt: str, system_prompt: Optional[str]) -> Dict[str, Any]:
        return call_llm_structured(
            prompt=prompt,
            schema=review_schema,
            randomize=False,
            system_prompt=system_prompt,
            trace_label=f"{scenario_key}:harness_review",
            max_tokens=config.reviewer.get("max_tokens"),
            llm_clients=reviewer_clients,
            max_retries=int(config.reviewer.get("max_retries", 2) or 2),
        )

    respond, state = build_harnessed_respond(
        config=config,
        scenario_key=scenario_key,
        action_space=action_space,
        student_respond=student_respond,
        review=review,
        parse_replacement=lambda payload: parse_response(json.dumps(payload), student_scenario),
        validate=validate_agentic_synthchat_response,
        stringify=stringify_response,
        logger=logger,
    )
    return respond, state, config
