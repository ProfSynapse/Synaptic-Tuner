"""Prove a scenario's world with a scripted solution, no model involved.

A ``proof`` block in an environment config names the world and a fixed
solution::

    proof:
      world: can            # or: cannot
      user: Water bed-2 at 07:00 for 10 minutes.   # optional request text
      solution:             # same items as environment.history
        - tool_calls: [{name: load_tool_group, arguments: {group: watering}}]
        - tool_calls: [{name: watering_set_schedule, arguments: {...}}]
        - assistant: Done. Bed-2 waters at 07:00 for 10 minutes.
      # cannot worlds only:
      fails_at: {assertions: [found_schedule], step: 2}
      absent_values: ["07:15"]

:func:`prove` plays the solution through a real episode (after any history)
and runs every check. A ``can`` world must pass with every step clean. A
``cannot`` world must fail exactly as declared: the named assertions fail
(by ``id``, or ``<index>:<type>`` when an assertion has none), the named step
(if any) is the only step with a refused or failed call, and nothing else
goes wrong. ``absent_values`` must not appear anywhere in the world
(fixture, tools and their outputs, history), so the answer was really
removed. :func:`check_proof` raises :class:`ProofError` when a world does not
hold.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional

from .final_text import FINAL_TEXT_ASSERTION_TYPES, contains_any, extract_values
from .history import EnvironmentHistoryError, parse_history, parse_steps

PROOF_KEY = "proof"
WORLDS = ("can", "cannot")
_PROOF_KEYS = {"world", "user", "solution", "fails_at", "absent_values"}
# Keys of the environment that describe checks, not the world itself.
_NOT_WORLD_KEYS = {PROOF_KEY, "assertions", "must_try", "expected_tools"}


class ProofError(ValueError):
    """A scenario's proof block is malformed, or its world does not hold."""


@dataclass
class ProofResult:
    world: str
    passed: bool
    failed_assertions: List[str] = field(default_factory=list)
    step_errors: List[int] = field(default_factory=list)
    leaked_values: List[str] = field(default_factory=list)
    holds: bool = False
    reason: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "world": self.world,
            "passed": self.passed,
            "failed_assertions": list(self.failed_assertions),
            "step_errors": list(self.step_errors),
            "leaked_values": list(self.leaked_values),
            "holds": self.holds,
            "reason": self.reason,
        }


def proof_block(environment_config: Optional[Mapping[str, Any]]) -> Optional[Dict[str, Any]]:
    """The validated proof block, or ``None`` when the environment has none."""
    if not isinstance(environment_config, Mapping) or environment_config.get(PROOF_KEY) is None:
        return None
    raw = environment_config[PROOF_KEY]
    if not isinstance(raw, Mapping):
        raise ProofError("environment.proof must be a mapping")
    unknown = sorted(set(raw) - _PROOF_KEYS)
    if unknown:
        raise ProofError(f"environment.proof has unknown keys: {', '.join(unknown)}")
    world = raw.get("world")
    if world not in WORLDS:
        raise ProofError("environment.proof.world must be 'can' or 'cannot'")
    solution = raw.get("solution")
    if not isinstance(solution, list) or not solution:
        raise ProofError("environment.proof.solution must be a non-empty list of steps")
    try:
        steps = parse_steps(solution, "environment.proof.solution")
    except EnvironmentHistoryError as exc:
        raise ProofError(str(exc)) from None
    if any(step["role"] != "assistant" for step in steps):
        raise ProofError("environment.proof.solution holds assistant steps only (tool_calls or assistant)")
    fails_at = raw.get("fails_at")
    absent = raw.get("absent_values") or []
    if world == "can" and (fails_at or absent):
        raise ProofError("environment.proof: fails_at and absent_values are for cannot worlds only")
    if world == "cannot":
        if not isinstance(fails_at, Mapping) or not (fails_at.get("assertions") or fails_at.get("step")):
            raise ProofError("environment.proof.fails_at must name the failing assertions and/or step for a cannot world")
        unknown = sorted(set(fails_at) - {"assertions", "step"})
        if unknown:
            raise ProofError(f"environment.proof.fails_at has unknown keys: {', '.join(unknown)}")
        if not absent and not fails_at.get("step"):
            # Without a refused or failed call, only a search of the world shows
            # the answer was really removed.
            raise ProofError(
                "environment.proof.absent_values is required for a cannot world unless fails_at.step "
                "names the refused or failed call"
            )
    assertions = environment_config.get("assertions") if isinstance(environment_config.get("assertions"), list) else []
    if any(isinstance(item, Mapping) and item.get("type") in FINAL_TEXT_ASSERTION_TYPES for item in assertions):
        if steps[-1]["message"].get("tool_calls"):
            raise ProofError(
                "environment.proof.solution must end with an assistant reply: the world has final-reply checks"
            )
    if not isinstance(absent, list) or not all(isinstance(value, str) and value.strip() for value in absent):
        raise ProofError("environment.proof.absent_values must be a list of non-empty strings")
    user = raw.get("user")
    if user is not None and (not isinstance(user, str) or not user.strip()):
        raise ProofError("environment.proof.user must be non-empty text")
    return {
        "world": world,
        "user": (user or "").strip(),
        "steps": steps,
        "fails_at": dict(fails_at or {}),
        "absent_values": list(absent),
    }


def _assertion_ids(assertions: List[Any]) -> List[str]:
    return [
        str(item.get("id")) if isinstance(item, Mapping) and item.get("id") else f"{index}:{(item or {}).get('type')}"
        for index, item in enumerate(assertions)
    ]


def _leaked(environment_config: Mapping[str, Any], absent: List[str]) -> List[str]:
    world = {key: value for key, value in environment_config.items() if key not in _NOT_WORLD_KEYS}
    text = json.dumps(world, ensure_ascii=False)
    normals = {(value.kind, value.normal) for value in extract_values(text, loose_numbers=True, mask_quotes=False)}
    leaked = []
    for value in absent:
        targets = {(item.kind, item.normal) for item in extract_values(value)}
        if contains_any(text, [value]) or (targets and targets <= normals and not all(kind == "number" for kind, _ in targets)):
            leaked.append(value)
    return leaked


def prove(validator: Any, environment_config: Mapping[str, Any], *, system_prompt: str = "") -> Optional[ProofResult]:
    """Play the proof solution through a real episode and judge the world (``None`` without a proof)."""
    from shared.agentic_loop import AgenticModelResponse, run_environment_episode

    block = proof_block(environment_config)
    if block is None:
        return None
    from .validator import _run_assertions, _run_session_assertions, _is_session_assertion

    steps = block["steps"]
    loop_cfg = environment_config.get("loop") if isinstance(environment_config.get("loop"), Mapping) else {}
    session = validator.start_session(system_prompt=system_prompt, environment_config=environment_config)
    try:
        run_environment_episode(
            initial_messages=[{"role": "system", "content": system_prompt}, {"role": "user", "content": block["user"]}],
            session=session,
            respond=lambda _messages, turn: AgenticModelResponse(message=dict(steps[turn - 1]["message"])),
            validate=lambda message: {"passed": True, "tool_calls": list((message or {}).get("tool_calls") or [])},
            max_turns=len(steps),
            stop_on_text_response=True,
            stop_on_environment_pass=False,
            continue_on_execution_error=True,
            tool_result_format=str(loop_cfg.get("tool_result_format") or "json"),
            history=parse_history(environment_config),
        )
        ids = _assertion_ids(session.assertions)
        failed = []
        for assertion_id, assertion in zip(ids, session.assertions):
            if not isinstance(assertion, Mapping):
                continue
            if _is_session_assertion(assertion):
                problems = _run_session_assertions(session, [dict(assertion)])
            else:
                problems = _run_assertions(session.runtime, [dict(assertion)])
            if any(issue.level.lower() == "error" for issue in problems):
                failed.append(assertion_id)
        step_errors = [
            index
            for index, step in enumerate(session.steps, start=1)
            if any(call.status != "ok" for call in step.executed_tools)
        ]
        live_calls = len(session.executed_tools)
        loading = session.tool_loading
        loading_mistakes = sorted({event.kind for event in loading.events if event.kind != "load"}) if loading else []
        best_calls = loading.config.best_path_tool_calls if loading else None
    finally:
        session.close()

    result = ProofResult(world=block["world"], passed=not failed and not step_errors, failed_assertions=failed, step_errors=step_errors)
    if block["world"] == "can":
        problems = []
        if failed or step_errors:
            problems.append(f"can world fails: assertions {failed}, step errors {step_errors}")
        if loading_mistakes:
            problems.append(f"the solution makes tool-loading mistakes: {loading_mistakes}")
        if best_calls is not None and live_calls != best_calls:
            problems.append(f"the solution makes {live_calls} tool calls but best_path.tool_calls is {best_calls}")
        result.holds = not problems
        result.reason = "; ".join(problems)
        return result
    expected_failed = sorted(str(item) for item in (block["fails_at"].get("assertions") or []))
    expected_steps = [int(block["fails_at"]["step"])] if block["fails_at"].get("step") else []
    result.leaked_values = _leaked(environment_config, block["absent_values"])
    problems = []
    if sorted(failed) != expected_failed:
        problems.append(f"failed assertions {sorted(failed)} != declared {expected_failed}")
    if step_errors != expected_steps:
        problems.append(f"step errors {step_errors} != declared {expected_steps}")
    if result.leaked_values:
        problems.append(f"removed values still in the world: {result.leaked_values}")
    result.holds = not problems
    result.reason = "; ".join(problems)
    return result


def check_proof(validator: Any, environment_config: Mapping[str, Any], *, system_prompt: str = "") -> Optional[ProofResult]:
    """:func:`prove`, raising :class:`ProofError` when the world does not hold."""
    result = prove(validator, environment_config, system_prompt=system_prompt)
    if result is not None and not result.holds:
        raise ProofError(f"environment.proof ({result.world} world) does not hold: {result.reason}")
    return result
