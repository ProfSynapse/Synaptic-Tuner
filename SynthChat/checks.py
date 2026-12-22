"""SynthChat Checks - an answer's checks in code, beside the final judge.

Location: SynthChat/checks.py
Purpose: ``final_judge.checks``: named assertions on the finished episode, or
         questions to the command that the person running generation set. A
         failed one fails the answer, whatever the judge says, and can start
         the next try with its own fixed sentence as feedback. One that could
         not run says nothing about the answer. The judge never sees any of it.
Usage: Checked by generator.py before any model call, run by agentic/episode.py
       at the end of the episode (the command by generator.py), and weighed by
       generator.py and tries.py.
"""

import json
import re
from difflib import get_close_matches
from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple

from shared.environments.assertion_settings import assertion_name_problem, assertion_problem

from shared.environments.external_executor import ExternalToolExecutorError

from .judge_rubrics import STAGES_WITH_JUDGES
from .template_utils import _render_template_object

PASS, FAIL, ERROR = "pass", "fail", "error"
_WHERE = "final_judge.checks"
_KEYS = {"id", "name", "feedback"}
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
    if any("answer_checker" in (block or {}) for block in (scenario, scenario.get("environment"))):
        raise ValueError("answer_checker can only be set by the person running generation (--answer-checker-config)")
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
        if not isinstance(entry, Mapping) or set(entry) not in (_KEYS | {"assertion"}, _KEYS | {"command"}):
            raise ValueError(f"{where} needs exactly these: id, name, feedback, and either assertion or command: true")
        for key in ("id", "name", "feedback"):
            if not isinstance(entry[key], str) or not entry[key].strip():
                raise ValueError(f"{where}.{key} must be a non-empty text")
            if _VARIABLE.search(entry[key]):
                raise ValueError(f"{where}.{key} is always the same text: variables are only filled in the assertion")
        check = {key: entry[key].strip() for key in ("id", "name", "feedback")}
        if check["id"] in {earlier["id"] for earlier in checks}:
            raise ValueError(f"{where}: the id '{check['id']}' is used twice")
        if "command" in entry:
            if entry["command"] is not True:
                raise ValueError(f"{where}.command must be true: only the person running generation can say which command")
            checks.append({**check, "command": True})
            continue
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
        if "command" in check:
            continue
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
    """Every assertion on a finished episode."""
    return [_saved(check, *session.run_check(check["assertion"])) for check in checks if "assertion" in check]


def _saved(check: Mapping[str, Any], result: str, detail: Optional[str]) -> Dict[str, Any]:
    """One check's result. ``detail`` is for a person and never goes to a model."""
    return {
        "id": check["id"],
        "name": check["name"],
        "result": result,
        "detail": detail,
        **({"feedback": check["feedback"]} if result == FAIL else {}),
    }


def check_command(scenario: Mapping[str, Any], checker: Any) -> None:
    """Refuse a check that the command can't answer, or that has no command."""
    for check in checks_of(scenario):
        where = f"{_WHERE} ('{check['id']}')"
        if "command" in check and checker is None:
            raise ValueError(
                f"{where} needs a command, which only the person running generation can set: pass --answer-checker-config"
            )
        if "command" in check and check["id"] not in checker.checks:
            raise ValueError(f"{where}: the answer checker only answers {', '.join(checker.checks)}")


def run_command_checks(
    scenario: Mapping[str, Any],
    checker: Any,
    results: List[Dict[str, Any]],
    *,
    scenario_key: str,
    episode_id: Optional[str],
    example: Mapping[str, Any],
    logger: Any = None,
) -> List[Dict[str, Any]]:
    """The results with the command's added, in the scenario's order. The command runs once for all its checks."""
    checks = checks_of(scenario)
    asked = [check["id"] for check in checks if "command" in check]
    if not asked:
        return results
    try:
        answers = checker.run(asked, scenario=scenario_key, episode_id=episode_id, conversation=plain_conversation(example))
    except ExternalToolExecutorError as exc:
        # What the command wrote to stderr may hold anything, so it goes to the log and not into the row.
        if logger:
            logger.warning(f"[{scenario_key}] no check by the command: {exc}")
        answers = {check: (ERROR, str(exc).split("; stderr: ")[0]) for check in asked}
    done = {result["id"]: result for result in results}
    return [_saved(check, *answers[check["id"]]) if "command" in check else done[check["id"]] for check in checks]


# What the runner says to the model to keep an episode going. Nobody in the conversation said it.
_SCAFFOLDING = {"judge_feedback", "validation_feedback", "final_text_request"}


def plain_conversation(example: Mapping[str, Any]) -> List[Dict[str, Any]]:
    """The whole conversation as the command gets it, the same in every tool format.

    ``earlier`` marks turns from before this answer. The model's reasoning is
    left out: it is no part of what it said or did.
    """
    messages = []
    for entry in example.get("conversation_trace") or example.get("conversations") or []:
        kind = str(entry.get("kind") or "")
        if kind in _SCAFFOLDING:
            continue
        message = entry["raw"] if isinstance(entry.get("raw"), dict) else entry
        role = "tool" if kind.endswith(("tool_feedback", "tool_context")) else entry.get("role")
        content = message.get("content")
        plain: Dict[str, Any] = {"role": role, "content": content if isinstance(content, str) else ""}
        calls = [call["function"] for call in message.get("tool_calls") or [] if isinstance(call.get("function"), dict)]
        if calls:
            plain["tool_calls"] = [{"name": call.get("name"), "arguments": _arguments(call.get("arguments"))} for call in calls]
        if kind.startswith("history_"):
            plain["earlier"] = True
        messages.append(plain)
    return messages


def _arguments(value: Any) -> Any:
    """Arguments as an object, or as they were written when they can't be read."""
    if not isinstance(value, str):
        return value
    try:
        return json.loads(value)
    except (ValueError, RecursionError):
        return value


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
