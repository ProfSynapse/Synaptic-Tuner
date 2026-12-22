"""Checks in code beside the final judge: ``final_judge.checks``.

The generating model and the judge are one fake server; no model runs.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tests" / "synthchat"))

from test_judge_tries import (  # noqa: E402
    BAD_REPLIES, CLEAN, EXAMPLE, LEFT_OUT, NATIVE_REPLIES, NATIVE_SCENARIO, RUBRIC, SCENARIOS, USER, _generator, _verdict,
)
from test_tool_loading_generation import fake_openai_server  # noqa: E402

from SynthChat.agentic.episode import build_turn_judge_template_vars  # noqa: E402
from SynthChat.checks import checks_of, require_runnable, without_checks  # noqa: E402
from SynthChat.generator import ScenarioLoader  # noqa: E402
from SynthChat.scripts.project_rollout_datasets import _build_kto_row  # noqa: E402
from SynthChat.tries import DEFAULT_FEEDBACK_TEMPLATE  # noqa: E402
from SynthChat.try_rows import is_unjudged  # noqa: E402
from shared.environments import EnvironmentValidator  # noqa: E402
from shared.environments.final_text import FINAL_TEXT_ASSERTION_TYPES  # noqa: E402
from shared.environments.validator import (  # noqa: E402
    _ASSERTION_KEYS, SESSION_ASSERTION_TYPES, EnvironmentSession, assertion_problem,
)

SAYS_TIME = {
    "id": "time",
    "name": "The reply names the time",
    "feedback": "The reply doesn't say when the bed is watered. Look it up and say it.",
    "assertion": {"type": "final_text_contains_any", "texts": ["07:00"]},
}
JUDGE = {"rubric": "garden_reply", "tries": 2}


@pytest.fixture
def rubrics(tmp_path):
    (tmp_path / "garden_reply.yaml").write_text(yaml.safe_dump(RUBRIC), encoding="utf-8")
    return tmp_path


def _run(replies, rubrics_dir, *, judge=JUDGE, checks=None, **scenario_changes):
    final = {"checks": [SAYS_TIME] if checks is None else checks, **({} if judge is None else {"judge": {"max_retries": 1, **judge}})}
    scenario = {**ScenarioLoader(SCENARIOS).get_scenario(NATIVE_SCENARIO), "final_judge": final, **scenario_changes}
    with fake_openai_server(replies) as (port, seen, pending):
        result = _generator(port, rubrics_dir, rubrics_dir / "run.jsonl").generate_single(
            scenario_key=NATIVE_SCENARIO, scenario=scenario, max_iterations=1, randomize_params=False
        )
    assert pending == []
    return result, [json.dumps(request["body"], ensure_ascii=False) for request in seen]


def _sent(feedback):
    return DEFAULT_FEEDBACK_TEMPLATE.replace("{example}", EXAMPLE).replace("{feedback}", feedback)


def _attempts(result):
    return result.example["metadata"]["tries"]["attempts"]


def _review(attempt):
    return attempt["example"]["metadata"]["stage_reviews"]["final"]


CHECK_LINE = f"| - {SAYS_TIME['name']}: {SAYS_TIME['feedback']}"


def test_a_failed_check_starts_the_next_try_though_the_judge_passed_the_answer(rubrics):
    result, requests = _run([USER, *BAD_REPLIES, _verdict(1.0), *NATIVE_REPLIES, _verdict(1.0, **CLEAN)], rubrics)
    assert result.success, result.stage_failures
    one, two = _attempts(result)
    assert (one["verdict"], two["verdict"]) == ("failed", "passed")
    assert two["feedback_sent"] == _sent(CHECK_LINE)
    assert one["training"] == {"allowed": False, "reasons": ["the check 'The reply names the time' failed"]}

    # Both results are kept, apart. The detail is for a person: no request has it.
    review = _review(one)
    assert review["judge"]["passed"] is True and review["passed"] is False
    detail = "Assertion failed: the final reply contains none of the expected texts"
    assert review["checks"] == [
        {"id": "time", "name": SAYS_TIME["name"], "result": "fail", "detail": detail, "feedback": SAYS_TIME["feedback"]}
    ]
    assert detail not in "".join(requests)
    passed = result.example["metadata"]["stage_reviews"]["final"]["checks"]
    assert passed == [{"id": "time", "name": SAYS_TIME["name"], "result": "pass", "detail": None}]
    # They are no part of the environment's own result.
    assert "checks" not in result.example["metadata"]["environment"]


def test_the_judge_never_sees_the_checks(rubrics):
    whole = "{scenario_json}\n{environment_result_json}\n{payload_json}\n{transcript}"
    judge = {"enabled": True, "prompt": whole, "output_schema": {"type": "object"}}
    _, requests = _run([USER, *BAD_REPLIES, json.dumps({"passed": True})], rubrics, judge=judge)
    asked = requests[-1]
    assert "watering_set_schedule" in asked and "final_judge" in asked
    for hidden in (SAYS_TIME["name"], SAYS_TIME["feedback"], "none of the expected texts", "checks"):
        assert hidden not in asked
    in_loop = build_turn_judge_template_vars(
        scenario_key="", scenario={"type": "tool", "final_judge": {"checks": [SAYS_TIME]}}, assistant_prompt="", system_context={},
        task_context={}, hard_requirements=[], quality_rubric=[], turn_payload={},
    )
    assert json.loads(in_loop["scenario_json"]) == {"type": "tool", "final_judge": {}}


def test_a_failed_check_needs_no_verdict_from_the_judge(rubrics):
    result, _ = _run([USER, *BAD_REPLIES, "no verdict here", *NATIVE_REPLIES, _verdict(1.0, **CLEAN)], rubrics)
    one, two = _attempts(result)
    assert (one["verdict"], two["verdict"]) == ("failed", "passed") and two["feedback_sent"] == _sent(CHECK_LINE)
    review = _review(one)
    assert review["judge"]["passed"] is None and review["judge"]["error"] and "unjudged" not in review
    assert one["training"]["reasons"] == [
        "the check 'The reply names the time' failed", "the final judge's verdict is: unjudged"
    ]
    assert not is_unjudged(one["example"]["metadata"])


def test_when_both_fail_the_feedback_has_both(rubrics):
    result, _ = _run([USER, *BAD_REPLIES, _verdict(0.2), *NATIVE_REPLIES, _verdict(1.0, **CLEAN)], rubrics)
    assert _attempts(result)[1]["feedback_sent"] == _sent(f"{CHECK_LINE}\n| - Covers everything asked: {LEFT_OUT}")


def test_a_passed_check_does_not_save_an_answer_the_judge_failed(rubrics):
    result, _ = _run([USER, *NATIVE_REPLIES, _verdict(0.2)], rubrics, judge={**JUDGE, "tries": 1})
    assert result.stage_failures == ["final"]


@pytest.fixture
def breaks(monkeypatch):
    """The check works on the untouched environment and can't run afterwards."""
    real, runs = EnvironmentSession.run_check, []

    def run_check(self, assertion):
        runs.append(assertion)
        return real(self, assertion) if len(runs) == 1 else ("error", "OSError: disk on fire")

    monkeypatch.setattr(EnvironmentSession, "run_check", run_check)


def test_a_check_that_could_not_run_is_no_fail_and_no_pass(rubrics, breaks):
    result, _ = _run([USER, *NATIVE_REPLIES, _verdict(1.0)], rubrics)
    [only] = _attempts(result)
    assert only["verdict"] == "unjudged" and result.stage_failures == ["final"]
    assert only["training"] == {"allowed": False, "reasons": ["the check 'The reply names the time' could not run"]}
    metadata = result.example["metadata"]
    assert is_unjudged(metadata) and metadata["stage_reviews"]["final"]["judge"]["passed"] is True
    assert metadata["stage_reviews"]["final"]["checks"][0]["detail"] == "OSError: disk on fire"
    row = {"conversations": result.example["conversations"], "metadata": metadata}
    assert _build_kto_row(Path("run.jsonl"), 1, row) is None


def test_a_broken_check_stays_out_of_the_feedback_when_the_judge_failed_the_answer(rubrics, breaks):
    result, requests = _run([USER, *BAD_REPLIES, _verdict(0.2), *NATIVE_REPLIES, _verdict(1.0, **CLEAN)], rubrics)
    one, two = _attempts(result)
    assert (one["verdict"], two["verdict"]) == ("failed", "unjudged")
    assert _review(one)["checks"][0]["result"] == "error"
    assert two["feedback_sent"] == _sent(f"| - Covers everything asked: {LEFT_OUT}") and "disk on fire" not in "".join(requests)


def test_checks_work_without_a_judge(rubrics):
    result, requests = _run([USER, *BAD_REPLIES], rubrics, judge=None)
    assert result.stage_failures == ["final"] and len(requests) == 4
    assert result.example["metadata"]["stage_reviews"]["final"]["judge"] is None


def test_a_check_uses_the_task_of_the_scenario(rubrics):
    check = {**SAYS_TIME, "assertion": {"type": "final_text_contains_any", "texts": ["{task_time}"]}}
    result, _ = _run([USER, *NATIVE_REPLIES], rubrics, judge=None, checks=[check], task_context={"time": "07:00"})
    assert result.success, result.stage_failures
    with pytest.raises(ValueError, match=r"nothing fills \{task_tiem\}"):
        _run([], rubrics, checks=[{**check, "assertion": {**check["assertion"], "texts": ["{task_tiem}"]}}], task_context={"time": "07:00"})


# ---------------------------------------------------------------------------
# Refused before any model call
# ---------------------------------------------------------------------------


def _with(**changes):
    return [{**SAYS_TIME, **changes}]


@pytest.mark.parametrize(
    ("checks", "message"),
    [
        ([], "at least one check"),
        ({"time": SAYS_TIME}, "must be a list"),
        ([{key: value for key, value in SAYS_TIME.items() if key != "feedback"}], r"checks\[0\] needs exactly these"),
        (_with(expected="90"), r"checks\[0\] needs exactly these"),
        (_with(name=" "), "name must be a non-empty text"),
        ([SAYS_TIME, SAYS_TIME], "the id 'time' is used twice"),
        (_with(assertion="07:00"), "must be a mapping"),
        (_with(assertion={"type": "file_contain", "path": "a.md", "text": "x"}), "unknown assertion type: file_contain"),
        (_with(assertion={"type": "file_contains", "path": "a.md"}), "file_contains needs text"),
        (_with(assertion={"type": "file_contains", "path": "a.md", "txt": "x"}), "needs text and doesn't read txt"),
        (_with(assertion={"type": "file_not_contains", "path": "a.md", "text": ""}), "text must be a non-empty text"),
        (_with(assertion={"type": "final_text_contains_any", "texts": "07:00"}), "texts must be a list"),
        (_with(assertion={"type": "final_text_contains_any", "texts": ["07:00", ""]}), "texts must be a list"),
        (_with(assertion={"type": "file_matches_regex", "path": "a.md", "pattern": "("}), "bad pattern"),
        (_with(assertion={"type": "file_line_contains", "path": "a.md", "line": 0, "text": "x"}), "line must be a whole number"),
        (_with(assertion={"type": "final_text_flags", "flags": []}), "never fails"),
        (_with(assertion={"type": "final_text_grounded", "kinds": ["colour"]}), "'time' can't run: .*malformed"),
    ],
)
def test_a_check_that_could_not_settle_anything_is_refused(rubrics, checks, message):
    with pytest.raises(ValueError, match=message):
        _run([], rubrics, checks=checks)


def test_checks_need_a_finished_tool_loop_and_an_answer_that_stays(rubrics):
    with pytest.raises(ValueError, match="the loop is off"):
        _run([], rubrics, environment={"fixture": {"files": {"a.md": "a"}}})
    with pytest.raises(ValueError, match="rewrites the answer"):
        _run([], rubrics, rubrics={"response": ["garden_reply"]})


def test_a_check_on_a_tool_group_needs_tool_loading():
    checks = checks_of({"final_judge": {"checks": _with(assertion={"type": "group_loaded", "group": "watering"})}})
    with pytest.raises(ValueError, match="requires a tool_loading block"):
        require_runnable(checks, EnvironmentValidator(backend="local"), {"loop": {"enabled": True}})


def test_hiding_the_checks_leaves_the_scenario_itself_alone():
    scenario = {"type": "tool", "final_judge": {"checks": [SAYS_TIME], "enforce": False}}
    assert without_checks(scenario) == {"type": "tool", "final_judge": {"enforce": False}}
    assert scenario["final_judge"]["checks"] == [SAYS_TIME]


# ---------------------------------------------------------------------------
# One assertion on a finished episode
# ---------------------------------------------------------------------------


@pytest.fixture
def session():
    environment = {"fixture": {"files": {"budget.md": "Hall 50\nFood 40\nTotal 80\n", "bad.md": "---\n[\n---\n"}, "directories": ["notes"]}}
    session = EnvironmentValidator(backend="local").start_session(system_prompt="", environment_config=environment)
    session.finalize(final_text='The total is 80. The "blue folder" has it.', final=True, transcript=["Total 80"])
    yield session
    session.close()


@pytest.mark.parametrize(
    ("assertion", "result"),
    [
        ({"type": "file_contains", "path": "budget.md", "text": "80"}, "pass"),
        ({"type": "file_contains", "path": "budget.md", "text": "90"}, "fail"),
        # The answer never made the file.
        ({"type": "file_contains", "path": "other.md", "text": "90"}, "fail"),
        ({"type": "frontmatter_has_key", "path": "other.md", "field": "title"}, "fail"),
        ({"type": "frontmatter_has_key", "path": "budget.md", "field": "title"}, "fail"),
        ({"type": "frontmatter_has_key", "path": "bad.md", "field": "title"}, "fail"),
        # Something is there, but it can't be read as a file.
        ({"type": "file_contains", "path": "notes", "text": "90"}, "error"),
        ({"type": "tool_called", "tool": "save"}, "fail"),
        ({"type": "tool_not_called", "tool": "save"}, "pass"),
        # The quote is only noted for a person.
        ({"type": "final_text_grounded"}, "pass"),
        ({"type": "file_contain", "path": "budget.md", "text": "80"}, "error"),
    ],
)
def test_one_assertion_ends_as_pass_fail_or_error(session, assertion, result):
    assert session.run_check(assertion)[0] == result
    assert session.issues == []


def test_every_assertion_that_can_run_has_its_keys_written_down(session):
    source = (ROOT / "shared" / "environments" / "validator.py").read_text(encoding="utf-8")
    body = source[source.index("def _run_assertions"):source.index("SESSION_ASSERTION_TYPES = ")]
    in_files = {name for name in _ASSERTION_KEYS if f'"{name}"' in body}
    assert set(_ASSERTION_KEYS) - in_files == SESSION_ASSERTION_TYPES - {"final_text_flags"}
    assert {line.split('"')[1] for line in body.splitlines() if line.strip().startswith("if atype == ")} <= in_files
    assert FINAL_TEXT_ASSERTION_TYPES <= set(_ASSERTION_KEYS) | {"final_text_flags"}
    assert assertion_problem({"type": "frontmatter_field_equals", "path": "a.md", "field": "done", "value": False}) is None
