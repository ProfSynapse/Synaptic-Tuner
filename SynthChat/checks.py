"""SynthChat Checks - an answer's checks in code, beside the final judge.

Location: SynthChat/checks.py
Purpose: ``final_judge.checks``: named assertions on the finished episode. A
         failed one fails the answer, whatever the judge says, and can start
         the next try with its own fixed sentence as feedback. One that could
         not run says nothing about the answer. The judge never sees any of it.
Usage: Checked by generator.py before any model call, run by agentic/episode.py
       at the end of the episode, and weighed by review.py and tries.py.
"""

import json
import re
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence

from shared.environments.validator import assertion_problem

PASS, FAIL, ERROR = "pass", "fail", "error"
_WHERE = "final_judge.checks"
_KEYS = {"id", "name", "feedback", "assertion"}
_TASK_VARIABLE = re.compile(r"\{task_\w+\}")


def checks_of(scenario: Mapping[str, Any], render: Optional[Callable[[Any], Any]] = None) -> List[Dict[str, Any]]:
    """The scenario's checks. Raises ValueError naming a bad one.

    ``name`` is the short label a person reads beside the result. ``feedback``
    is what the next try is told: always the same sentence, so it can't give
    the right answer away. ``render`` fills the assertion's template variables,
    once the scenario's task is known.
    """
    final = scenario.get("final_judge")
    raw = final.get("checks") if isinstance(final, Mapping) else None
    if raw is None:
        return []
    if not isinstance(raw, list) or not raw:
        raise ValueError(f"{_WHERE} must be a list with at least one check")
    if (scenario.get("rubrics") or {}).get("response"):
        raise ValueError(f"{_WHERE} can't be used with rubrics.response, which rewrites the answer after it was checked")
    checks: List[Dict[str, Any]] = []
    for number, entry in enumerate(raw):
        where = f"{_WHERE}[{number}]"
        if not isinstance(entry, Mapping) or set(entry) != _KEYS:
            raise ValueError(f"{where} needs exactly these: id, name, feedback and assertion")
        for key in ("id", "name", "feedback"):
            if not isinstance(entry[key], str) or not entry[key].strip():
                raise ValueError(f"{where}.{key} must be a non-empty text")
        check = {key: entry[key].strip() for key in ("id", "name", "feedback")}
        if check["id"] in {earlier["id"] for earlier in checks}:
            raise ValueError(f"{where}: the id '{check['id']}' is used twice")
        check["assertion"] = entry["assertion"] if render is None else render(entry["assertion"])
        problem = assertion_problem(check["assertion"], variables_allowed=render is None)
        if problem is None and render is not None:
            left = _TASK_VARIABLE.search(json.dumps(check["assertion"], ensure_ascii=False, default=str))
            problem = left and f"nothing fills {left.group(0)}"
        if problem:
            raise ValueError(f"{where} ('{check['id']}'): {problem}")
        checks.append(check)
    return checks


def without_checks(scenario: Mapping[str, Any]) -> Dict[str, Any]:
    """The scenario as a judge may see it."""
    final = scenario.get("final_judge")
    if not isinstance(final, Mapping) or "checks" not in final:
        return dict(scenario)
    return {**scenario, "final_judge": {key: value for key, value in final.items() if key != "checks"}}


def require_runnable(checks: Sequence[Mapping[str, Any]], environment_validator: Any, environment_config: Mapping[str, Any]) -> None:
    """Refuse a check that can't run, before any model call, by trying it on the untouched environment."""
    if not checks:
        return
    session = environment_validator.start_session(system_prompt="", environment_config=dict(environment_config))
    try:
        session.finalize(final_text="-", final=True)
        broken = [result for result in run_checks(checks, session) if result["result"] == ERROR]
    finally:
        session.close()
    if broken:
        raise ValueError(f"{_WHERE}: '{broken[0]['id']}' can't run: {broken[0]['detail']}")


def run_checks(checks: Sequence[Mapping[str, Any]], session: Any) -> List[Dict[str, Any]]:
    """Every check on a finished episode. ``detail`` is for a person and never goes to a model."""
    results = []
    for check in checks:
        result, detail = session.run_check(check["assertion"])
        results.append({
            "id": check["id"],
            "name": check["name"],
            "result": result,
            "detail": detail,
            **({"feedback": check["feedback"]} if result == FAIL else {}),
        })
    return results


def with_result(review: Optional[Mapping[str, Any]], result: str) -> List[Dict[str, Any]]:
    """The checks of a final review that ended with this result."""
    return [check for check in (review or {}).get("checks") or [] if check["result"] == result]
