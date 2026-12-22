"""SynthChat Checks - an answer's checks in code, beside the final judge.

Location: SynthChat/checks.py
Purpose: ``final_judge.checks``: named assertions on the finished episode. A
         failed one fails the answer, whatever the judge says, and can start
         the next try with its own fixed sentence as feedback. One that could
         not run says nothing about the answer. The judge never sees any of it.
Usage: Checked by generator.py before any model call, run by agentic/episode.py
       at the end of the episode, and weighed by generator.py and tries.py.
"""

import re
from difflib import get_close_matches
from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple

from shared.environments.assertion_settings import assertion_name_problem, assertion_problem

from .judge_rubrics import STAGES_WITH_JUDGES
from .template_utils import _render_template_object

PASS, FAIL, ERROR = "pass", "fail", "error"
_WHERE = "final_judge.checks"
_KEYS = {"id", "name", "feedback", "assertion"}
# Also "{ task_total }" and "{task-total}", which nothing would ever fill.
_VARIABLE = re.compile(r"\{\s*[^\W\d][\w.-]*\s*\}")
_IN_DOUBLE_BRACES = re.compile(r"\{\{\s*[^\W\d][\w.-]*\s*\}\}")


def _refuse_misplaced(scenario: Mapping[str, Any]) -> None:
    """A block that nothing reads would let every answer through unchecked."""
    if isinstance(scenario.get("final_judge"), list):
        raise ValueError(f"final_judge must be a mapping, not a list; an answer's checks go in {_WHERE}")
    places: List[Tuple[str, Any]] = [("", scenario)]
    for key, value in scenario.items():
        if key in (*STAGES_WITH_JUDGES, "judge", "environment", "final") or get_close_matches(str(key).lower(), ["final_judge"], cutoff=0.8):
            places.append((f"{key}.", value))
            if isinstance(value, Mapping):
                places += [(f"{key}.{inner}.", value.get(inner)) for inner in ("judge", "in_loop", "final_judge")]
    for where, block in places:
        for key in block if isinstance(block, Mapping) else ():
            name = str(key).lower()
            alike = bool(get_close_matches(name, ["checks"], cutoff=0.8))
            if where.startswith("final"):  # nothing else in there has such a name, but for judge.feedback_checks
                alike = ("check" in name or "assertion" in name) and not name.startswith("feedback")
            if alike and f"{where}{key}" != _WHERE:
                raise ValueError(f"{where}{key} is not read: an answer's checks go in {_WHERE}")


def checks_of(scenario: Mapping[str, Any]) -> List[Dict[str, Any]]:
    """The scenario's checks as written. Raises ValueError naming a bad or misplaced one.

    ``name`` is the short label a person reads beside the result. ``feedback``
    is what the next try is told: always the same sentence, so it can't give
    the right answer away.
    """
    _refuse_misplaced(scenario)
    final = scenario.get("final_judge")
    if not isinstance(final, Mapping) or "checks" not in final:
        return []
    raw = final["checks"]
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
            if _VARIABLE.search(entry[key]):
                raise ValueError(f"{where}.{key} is always the same text: variables are only filled in the assertion")
        check = {key: entry[key].strip() for key in ("id", "name", "feedback")}
        if check["id"] in {earlier["id"] for earlier in checks}:
            raise ValueError(f"{where}: the id '{check['id']}' is used twice")
        problem = assertion_problem(entry["assertion"], filled=False)
        if problem:
            raise ValueError(f"{where} ('{check['id']}'): {problem}")
        checks.append({**check, "assertion": entry["assertion"]})
    return checks


def filled_checks(
    scenario: Mapping[str, Any],
    *,
    template_vars: Mapping[str, str],
    task_context: Optional[Dict[str, Any]],
    environment_config: Optional[Mapping[str, Any]],
    tool_schema: Optional[Mapping[str, Any]],
) -> List[Dict[str, Any]]:
    """The checks with their variables filled, ready to run.

    Raises ValueError for one that this task or environment can't settle: a
    variable that nothing fills, or a tool or group that isn't there.
    """
    checks = checks_of(scenario)
    for check in checks:
        problem = next((found for text in _texts(check["assertion"]) if (found := _unfilled(text, template_vars, task_context))), None)
        if problem is None:
            check["assertion"] = _render_template_object(check["assertion"], template_vars, task_context)
            problem = assertion_problem(check["assertion"]) or assertion_name_problem(
                check["assertion"], environment_config, tool_schema
            )
        if problem:
            raise ValueError(f"{_WHERE} ('{check['id']}'): {problem}")
    return checks


def _texts(value: Any) -> Iterator[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, (Mapping, list)):
        for item in value.values() if isinstance(value, Mapping) else value:
            yield from _texts(item)


def _unfilled(text: str, template_vars: Mapping[str, str], task_context: Optional[Mapping[str, Any]]) -> Optional[str]:
    double = _IN_DOUBLE_BRACES.search(text)
    if double:
        return f"{double.group(0)} has double braces: a variable takes single ones"
    for found in _VARIABLE.findall(text):
        name = found[1:-1]
        if name not in template_vars:
            return f"nothing fills {found}. To find these very characters in a file, use file_matches_regex with \\{{ and \\}}"
        if name.startswith("task_") and name != "task_context_json" and (task_context or {}).get(name[len("task_"):]) is None:
            return f"{found} has no value in this task"
    return None


def without_checks(scenario: Mapping[str, Any]) -> Dict[str, Any]:
    """The scenario as a judge may see it."""
    final = scenario.get("final_judge")
    if not isinstance(final, Mapping) or "checks" not in final:
        return dict(scenario)
    return {**scenario, "final_judge": {key: value for key, value in final.items() if key != "checks"}}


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


def weigh_checks(
    review: Optional[Dict[str, Any]], checks: List[Dict[str, Any]], stage_config: Optional[Mapping[str, Any]]
) -> Optional[Dict[str, Any]]:
    """The final review with the checks' results in it.

    Outside run_stage_review on purpose: a failed check counts and is saved
    however that ended, also when it returned before asking the judge.
    """
    if not checks:
        return review
    if review is None:  # no gates and no judge
        enforce = bool((stage_config or {}).get("enforce", True))
        review = {"stage": "final", "enforce": enforce, "passed": True, "gates": [], "judge": None}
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


def with_result(review: Optional[Mapping[str, Any]], result: str) -> List[Dict[str, Any]]:
    """The checks of a final review that ended with this result."""
    return [check for check in (review or {}).get("checks") or [] if check["result"] == result]
