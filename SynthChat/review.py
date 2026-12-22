"""SynthChat Review - Stage review orchestration and judge template building.

Location: SynthChat/review.py
Purpose: Run stage-level quality reviews combining gate checks and LLM judges,
         and build the template variables and payloads they need.
Usage: Called by SynthChatGenerator during each stage of generation to evaluate
       quality before proceeding to the next stage.
"""

import json
from typing import Any, Dict, List, Optional

from .checks import ERROR, FAIL, without_checks, with_result
from .judge_rubrics import RubricSource, build_rubric_judge
from .stage_gates import run_stage_gates
from .template_utils import _make_json_safe, environment_for_prompt
from .workspace.fixture_helpers import _merged_fixture_from_config
from shared.stage_judges import ConfigurableStageJudge


def run_stage_review(
    *,
    stage_name: str,
    stage_config: Optional[Dict[str, Any]],
    scenario_key: str,
    scenario: Dict[str, Any],
    task_context: Dict[str, Any],
    payload: Dict[str, Any],
    llm_client: Any,
    get_stage_llm_clients: Any,
    logger: Any = None,
    load_rubric: Optional[RubricSource] = None,
    had_feedback: Any = None,
    checks: Optional[List[Dict[str, Any]]] = None,
) -> Optional[Dict[str, Any]]:
    """Run gate checks and optional judge for a generation stage.

    ``checks`` are the results of ``final_judge.checks``. They are weighed here
    and saved beside the judge, which never sees them.

    ``had_feedback`` (a tries.HadFeedback) is set for a try that had private
    feedback; see SynthChat/tries.py.
    """
    if not isinstance(stage_config, dict):
        return None

    gates_cfg = stage_config.get("gates") if isinstance(stage_config.get("gates"), list) else []
    judge_cfg = stage_config.get("judge") if isinstance(stage_config.get("judge"), dict) else {}
    if not gates_cfg and not judge_cfg and not checks:
        return None

    review: Dict[str, Any] = {
        "stage": stage_name,
        "enforce": bool(stage_config.get("enforce", True)),
        "passed": True,
        "gates": [],
        "judge": None,
    }

    gate_results = run_stage_gates(gates_cfg, payload)
    if gate_results:
        review["gates"] = [result.to_dict() for result in gate_results]
        if any(not result.passed for result in gate_results):
            review["passed"] = False
        if logger:
            failed = sum(1 for result in gate_results if not result.passed)
            logger.info(f"[{scenario_key}] {stage_name} gates done (failed={failed}/{len(gate_results)})")

    judge_result = run_configured_stage_judge(
        stage_name=stage_name,
        judge_config=judge_cfg,
        scenario_key=scenario_key,
        scenario=scenario,
        task_context=task_context,
        payload=payload,
        llm_client=llm_client,
        get_stage_llm_clients=get_stage_llm_clients,
        load_rubric=load_rubric,
        had_feedback=had_feedback,
    )
    if judge_result is not None:
        review["judge"] = judge_result
        if judge_result.get("passed", True) is None:
            # No verdict is not a fail, but it must not let the example through.
            review["unjudged"] = True
        if not judge_result.get("passed", True):
            review["passed"] = False
        min_quality_score = judge_cfg.get("min_quality_score")
        if min_quality_score is not None:
            score = judge_result.get("score")
            if score is None or float(score) < float(min_quality_score):
                review["passed"] = False
                review["judge"]["below_min_quality_score"] = True
        if logger:
            logger.info(
                f"[{scenario_key}] {stage_name} judge done "
                f"(passed={judge_result.get('passed')} score={judge_result.get('score')})"
            )

    if checks:
        review["checks"] = checks
        if with_result(review, FAIL):
            # A mistake was found, so a judge without a verdict no longer leaves it open.
            review["passed"] = False
            review.pop("unjudged", None)
        elif with_result(review, ERROR) and review["passed"]:
            # Nothing found a mistake, but nobody can say that there is none.
            review["passed"] = False
            review["unjudged"] = True

    return review


def review_unjudged_steps(judge_trace: Any) -> Optional[Dict[str, Any]]:
    """A review for steps that a rubric judge in the loop could not judge, or None.

    Like a final judge without a verdict, this is not a fail, but the example
    must not pass for a judged one.
    """
    steps = [entry["turn_index"] for entry in judge_trace or [] if entry.get("passed", True) is None]
    if not steps:
        return None
    return {"stage": "judge_in_loop", "enforce": True, "passed": False, "unjudged": True, "unjudged_steps": steps}


def build_environment_generation_review_payload(
    *,
    generated_environment: Dict[str, Any],
    seed_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Build a review payload from a generated environment spec."""
    environment = generated_environment.get("environment") if isinstance(generated_environment, dict) else {}
    fixture_snapshot = {}
    if isinstance(environment, dict):
        try:
            fixture = _merged_fixture_from_config(environment)
            fixture_snapshot = {
                "directories": list(fixture.directories),
                "files": [
                    {"path": path, "content": content}
                    for path, content in fixture.files.items()
                ],
            }
        except Exception as exc:
            fixture_snapshot = {"error": str(exc)}
    payload = {
        "value": {
            "environment": {
                "fixture": fixture_snapshot,
                "assertions": list(environment.get("assertions") or []) if isinstance(environment, dict) else [],
            },
            "system_context": generated_environment.get("system_context") if isinstance(generated_environment, dict) else {},
            "task_context": generated_environment.get("task_context") if isinstance(generated_environment, dict) else {},
        },
        "generated_environment": generated_environment,
    }
    if seed_id:
        payload["seed_id"] = seed_id
    return payload


def run_configured_stage_judge(
    *,
    stage_name: str,
    judge_config: Optional[Dict[str, Any]],
    scenario_key: str,
    scenario: Dict[str, Any],
    task_context: Dict[str, Any],
    payload: Dict[str, Any],
    llm_client: Any,
    get_stage_llm_clients: Any,
    load_rubric: Optional[RubricSource] = None,
    had_feedback: Any = None,
) -> Optional[Dict[str, Any]]:
    """Run an LLM-as-judge evaluation for a generation stage."""
    if isinstance(judge_config, dict) and "rubric" in judge_config:
        rubric_judge = build_rubric_judge(
            judge_config, load_rubric, get_stage_llm_clients(judge_config), had_feedback=had_feedback
        )
        if rubric_judge is None:
            return None
        variables = build_stage_judge_template_vars(
            stage_name=stage_name,
            scenario_key=scenario_key,
            scenario=scenario,
            task_context=task_context,
            payload=payload,
        )
        if had_feedback is not None:
            # The judge is told to go only by what it is shown, so it gets all
            # that the model was given (except the private text) and wrote.
            variables["transcript"] = whole_transcript(payload, had_feedback)
        return rubric_judge.judge(variables).to_dict()
    if not isinstance(judge_config, dict) or not bool(judge_config.get("enabled")):
        return None
    prompt_template = str(judge_config.get("prompt") or "").strip()
    if not prompt_template:
        return None

    judge = ConfigurableStageJudge(
        llm_client=llm_client,
        llm_clients=get_stage_llm_clients(judge_config),
        prompt_template=prompt_template,
        system_prompt=judge_config.get("system"),
        output_schema=judge_config.get("output_schema"),
        temperature=float(judge_config.get("temperature", 0.2) or 0.2),
        max_tokens=judge_config.get("max_tokens"),
        max_retries=int(judge_config.get("max_retries", 3) or 3),
    )
    template_vars = build_stage_judge_template_vars(
        stage_name=stage_name,
        scenario_key=scenario_key,
        scenario=scenario,
        task_context=task_context,
        payload=payload,
    )
    return judge.judge(template_vars).to_dict()


def build_stage_judge_template_vars(
    *,
    stage_name: str,
    scenario_key: str,
    scenario: Dict[str, Any],
    task_context: Dict[str, Any],
    payload: Dict[str, Any],
) -> Dict[str, str]:
    """Build the template variable dict for a stage judge prompt."""
    safe_payload = _make_json_safe(payload or {})
    if safe_payload.get("environment_result"):
        safe_payload["environment_result"] = environment_for_prompt(safe_payload["environment_result"])
    safe_scenario = _make_json_safe(without_checks(scenario or {}))
    safe_task_context = _make_json_safe(task_context or {})
    return {
        "stage_name": stage_name,
        "scenario_key": scenario_key,
        "scenario_json": json.dumps(safe_scenario, ensure_ascii=False, indent=2),
        "task_context_json": json.dumps(safe_task_context, ensure_ascii=False, indent=2),
        "payload_json": json.dumps(safe_payload, ensure_ascii=False, indent=2),
        "value_json": json.dumps(safe_payload.get("value"), ensure_ascii=False, indent=2),
        "text": str(safe_payload.get("text") or ""),
        "system_text": str(safe_payload.get("system_text") or ""),
        "user_text": str(safe_payload.get("user_text") or ""),
        "assistant_response_json": (
            safe_payload.get("assistant_response_json")
            if isinstance(safe_payload.get("assistant_response_json"), str)
            else json.dumps(safe_payload.get("assistant_response"), ensure_ascii=False, indent=2)
        ),
        "environment_result_json": json.dumps(safe_payload.get("environment_result") or {}, ensure_ascii=False, indent=2),
        "conversation_trace_json": json.dumps(safe_payload.get("conversation_trace") or [], ensure_ascii=False, indent=2),
        "transcript": render_transcript(safe_payload.get("conversation_trace") or []),
        "environment_issues_json": json.dumps(
            (safe_payload.get("environment_result") or {}).get("issues") or [], ensure_ascii=False, indent=2
        ),
        "hard_requirements_json": json.dumps(safe_payload.get("hard_requirements") or [], ensure_ascii=False, indent=2),
        "quality_rubric_json": json.dumps(safe_payload.get("quality_rubric") or [], ensure_ascii=False, indent=2),
    }


def whole_transcript(payload: Dict[str, Any], had_feedback: Any) -> str:
    """All that the model was given and wrote: the conversation with its system message and
    reasoning, the scenario's standing instructions and the tools it could call.
    """
    trace = payload.get("conversation_trace") or list(had_feedback.conversation)
    whole = []
    tools: list = []
    for entry in trace:
        if entry.get("role") == "assistant":
            tools = entry.get("tools") or tools
            message = entry["raw"] if isinstance(entry.get("raw"), dict) else entry
            texts = [message.get(name) for name in ("reasoning_content", "reasoning", "thinking")]
            reasoning = "\n".join(dict.fromkeys(text for text in texts if isinstance(text, str) and text.strip()))
            entry = {**entry, "raw": {**message, "reasoning_content": reasoning}}
        whole.append(entry)
    blocks = []
    if had_feedback.instructions:
        blocks.append(f"[standing instructions to the assistant]\n{had_feedback.instructions}")
    if tools:
        functions = [tool.get("function") or tool for tool in tools]
        listed = "\n".join(
            f"- {item.get('name')}: {_text(item.get('description'))}\n  parameters: {_text(item.get('parameters') or {})}"
            for item in functions
        )
        blocks.append(f"[tools the assistant could call]\n{listed}")
    return "\n\n".join([*blocks, render_transcript(whole)])


def render_transcript(trace: Any) -> str:
    """The conversation as a judge reads it: one block per message, in order.

    Earlier turns, the request, the assistant's reasoning, its tool calls
    (name and arguments), every tool result and the final reply, without the
    per-step tool lists and bookkeeping that make ``conversation_trace_json``
    long. Text is kept whole.
    """
    blocks = []
    for entry in trace if isinstance(trace, list) else []:
        if not isinstance(entry, dict):
            continue
        role = str(entry.get("role") or "")
        if role == "tool":
            blocks.append(f"[tool result]\n{_text(entry.get('content'))}")
            continue
        if role != "assistant":
            label = "earlier " + role if str(entry.get("kind") or "").startswith("history_") else role
            blocks.append(f"[{label}]\n{_text(entry.get('content'))}")
            continue
        raw = entry.get("raw") if isinstance(entry.get("raw"), dict) else {"content": entry.get("content")}
        prefix = "earlier assistant" if str(entry.get("kind") or "").startswith("history_") else "assistant"
        reasoning = _text(raw.get("reasoning_content")).strip()
        if reasoning:
            blocks.append(f"[{prefix} thinking]\n{reasoning}")
        for call in raw.get("tool_calls") or []:
            function = call.get("function") if isinstance(call, dict) else None
            if isinstance(function, dict):
                blocks.append(f"[{prefix} calls] {function.get('name')} {_text(function.get('arguments'))}")
        content = _text(raw.get("content")).strip()
        if content:
            blocks.append(f"[{prefix}]\n{content}")
    return "\n\n".join(blocks)


def _text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False)
