"""Checks in code beside the final judge: ``final_judge.checks``.

The generating model and the judge are one fake server; no model runs.
"""

from __future__ import annotations

import datetime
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
from SynthChat.checks import checks_of, filled_checks, without_checks  # noqa: E402
from SynthChat.generator import ScenarioLoader, SynthChatGenerator  # noqa: E402
from SynthChat.scripts.project_rollout_datasets import _build_kto_row  # noqa: E402
from SynthChat.tries import DEFAULT_FEEDBACK_TEMPLATE  # noqa: E402
from SynthChat.try_rows import is_unjudged  # noqa: E402
from shared.environments import EnvironmentValidator  # noqa: E402
from shared.environments.assertion_settings import ASSERTION_KEYS, assertion_problem  # noqa: E402
from shared.environments.final_text import FINAL_TEXT_ASSERTION_TYPES  # noqa: E402
from shared.environments.validator import SESSION_ASSERTION_TYPES  # noqa: E402
from shared.environments.types import ExecutedToolCall  # noqa: E402

SAYS_TIME = {
    "id": "time",
    "name": "The reply names the time",
    "feedback": "The reply doesn't say when the bed is watered. Look it up and say it.",
    "assertion": {"type": "final_text_contains_any", "texts": ["07:00"]},
}
JUDGE = {"rubric": "garden_reply", "tries": 2}


def _with(**changes):
    return [{**SAYS_TIME, **changes}]


@pytest.fixture
def rubrics(tmp_path):
    (tmp_path / "garden_reply.yaml").write_text(yaml.safe_dump(RUBRIC), encoding="utf-8")
    return tmp_path


def _run(replies, rubrics_dir, *, judge=JUDGE, checks=None, final_judge=None, **scenario_changes):
    final = {**(final_judge or {}), "checks": [SAYS_TIME] if checks is None else checks, **({} if judge is None else {"judge": {"max_retries": 1, **judge}})}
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


def test_the_judges_words_are_only_sent_when_the_judge_failed_the_answer(rubrics):
    # 0.6 is a low item, but the whole answer passes with 0.8.
    result, _ = _run([USER, *BAD_REPLIES, _verdict(0.6), *NATIVE_REPLIES, _verdict(1.0, **CLEAN)], rubrics)
    one, two = _attempts(result)
    assert _review(one)["judge"]["passed"] is True and two["feedback_sent"] == _sent(CHECK_LINE)


@pytest.mark.parametrize("tries", [1, 2])
def test_a_failed_check_fails_the_answer_where_the_judges_fail_is_let_through(rubrics, tries):
    judge, bad = {**JUDGE, "tries": tries}, [*BAD_REPLIES, _verdict(1.0)]
    again = [*BAD_REPLIES, _verdict(1.0, **CLEAN)] if tries == 2 else []
    result, _ = _run([USER, *bad, *again], rubrics, judge=judge, final_judge={"enforce": False})
    assert result.success is False and result.stage_failures == ["final"]
    assert "kto_candidate:positive" not in result.example["metadata"]["labels"]["flat"]

    (rubrics / "run.jsonl.tries.ndjson").unlink(missing_ok=True)
    let_through, _ = _run([USER, *NATIVE_REPLIES, _verdict(0.2)], rubrics, judge={**JUDGE, "tries": 1}, final_judge={"enforce": False})
    assert let_through.success is True


@pytest.mark.parametrize("tries", [1, 2])
def test_a_check_that_could_not_run_never_lets_an_answer_through(rubrics, breaks, tries):
    judge, low = {**JUDGE, "tries": tries}, [*BAD_REPLIES, _verdict(0.2)]
    again = [*BAD_REPLIES, _verdict(0.2, **CLEAN)] if tries == 2 else []
    result, _ = _run([USER, *low, *again], rubrics, judge=judge, final_judge={"enforce": False})
    assert result.success is False and "kto_candidate:positive" not in result.example["metadata"]["labels"]["flat"]


def test_a_passed_check_does_not_save_an_answer_the_judge_failed(rubrics):
    result, _ = _run([USER, *NATIVE_REPLIES, _verdict(0.2)], rubrics, judge={**JUDGE, "tries": 1})
    assert result.stage_failures == ["final"]


@pytest.fixture
def breaks(monkeypatch):
    def broken(*_):
        raise OSError("disk on fire")

    monkeypatch.setattr("shared.environments.validator.contains_any", broken)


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
    # What the variable holds is looked at too: these texts are fine until {task_time} turns out to be a list.
    with pytest.raises(ValueError, match="texts has a bad entry"):
        _run([], rubrics, checks=[check], task_context={"time": ["07:00"]})
    for variable in ("{task_tiem}", "{time}", "{ task_time }", "{task-time}", "{{task_time}}"):
        with pytest.raises(ValueError, match="nothing fills|double braces"):
            _run([], rubrics, checks=_with(assertion={**check["assertion"], "texts": [variable]}), task_context={"time": "07:00"})
    with pytest.raises(ValueError, match="has no value in this task"):
        _run([], rubrics, checks=[check], task_context={"time": None})


DUE = {"type": "frontmatter_field_equals", "path": "bill.md", "field": "due", "value": datetime.date(2026, 12, 22)}


@pytest.mark.parametrize("written", ["2026-12-22", '"2026-12-22"'])
@pytest.mark.parametrize("value", [datetime.date(2026, 12, 22), "2026-12-22", "{task_due}"])
@pytest.mark.parametrize("tries", [1, 2])
def test_a_date_is_the_same_date_however_it_was_written(rubrics, tries, value, written):
    environment = ScenarioLoader(SCENARIOS).get_scenario(NATIVE_SCENARIO)["environment"]
    environment = {**environment, "fixture": {"files": {"bill.md": f"---\ndue: {written}\n---\n"}}}
    result, _ = _run(
        [USER, *NATIVE_REPLIES, _verdict(1.0)], rubrics, judge={**JUDGE, "tries": tries}, checks=_with(assertion={**DUE, "value": value}),
        environment=environment, task_context={"due": datetime.date(2026, 12, 22)},
    )
    assert result.success, result.example["metadata"]["stage_reviews"]["final"]["checks"]


# ---------------------------------------------------------------------------
# Refused before any model call
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("checks", "message"),
    [
        ([], "at least one check"),
        ("", "at least one check"),
        ({"time": SAYS_TIME}, "must be a list"),
        ([{key: value for key, value in SAYS_TIME.items() if key != "feedback"}], r"checks\[0\] needs exactly these"),
        (_with(expected="90"), r"checks\[0\] needs exactly these"),
        (_with(name=" "), "name must be a non-empty text"),
        (_with(feedback="It should be {task_total}."), "always the same text"),
        ([SAYS_TIME, SAYS_TIME], "the id 'time' is used twice"),
        (_with(assertion="07:00"), "must be a mapping"),
        (_with(assertion={"type": "file_contain", "path": "a.md", "text": "x"}), "unknown assertion type: file_contain"),
        (_with(assertion={"type": "file_contains", "path": "a.md"}), "file_contains needs text"),
        (_with(assertion={"type": "file_contains", "path": "a.md", "txt": "x"}), "needs text and doesn't read txt"),
        (_with(assertion={"type": "file_not_contains", "path": "a.md", "text": ""}), "text must be a non-empty text"),
        (_with(assertion={"type": "final_text_contains_any", "texts": "07:00"}), "texts must be a list"),
        (_with(assertion={"type": "final_text_contains_any", "texts": ["07:00", ""]}), "texts has a bad entry"),
        (_with(assertion={"type": "file_matches_regex", "path": "a.md", "pattern": "("}), "bad pattern"),
        (_with(assertion={"type": "file_line_contains", "path": "a.md", "line": 0, "text": "x"}), "line must be a whole number"),
        (_with(assertion={"type": "final_text_flags", "flags": []}), "never fails"),
        (_with(assertion={"type": "final_text_grounded", "kinds": ["colour"]}), "kinds has 'colour'"),
        (_with(assertion={"type": "final_text_grounded", "kinds": ["quote"]}), "never fails"),
        (_with(assertion={"type": "final_text_grounded", "allowed": [90]}), "allowed has a bad entry"),
        # What YAML makes of an unquoted 12:30, yes and an empty value.
        (_with(assertion={"type": "final_text_not_contains_any", "texts": [750]}), "put it in quotes"),
        (_with(assertion={"type": "file_contains", "path": "a.md", "text": True}), "put it in quotes"),
        (_with(assertion={"type": "frontmatter_field_contains", "path": "a.md", "field": "due", "value": ""}), "value must be a non-empty"),
        (_with(assertion={"type": "frontmatter_field_equals", "path": "a.md", "field": "due", "value": None}), "value is empty"),
        (_with(assertion={"type": "tool_called", "tool": "beds_list", "status": "okay"}), "status must be one of: ok, error, blocked"),
        (_with(assertion={"type": "tool_called", "tool": "beds_list", "arguments": None}), "arguments must be a mapping"),
        (_with(assertion={"type": "tool_arguments_match", "tool": "beds_list"}), "needs fields and/or equal_except"),
        (_with(assertion={"type": "tool_arguments_match", "tool": "beds_list", "fields": {"time": 750}}), "'time' must be a text"),
        (_with(assertion={"type": "tool_arguments_match", "tool": "beds_list", "equal_except": {"fields": ["a", "b"], "ignroe": "x"}}),
         "takes fields and ignore, nothing else"),
        (_with(assertion={"type": "path_exists", "path": "../../x.md"}), "must stay inside the environment"),
        # Names that this scenario's tools don't have.
        (_with(assertion={"type": "tool_not_called", "tool": "watering_set_schedul"}), "did you mean 'watering_set_schedule'"),
        (_with(assertion={"type": "tool_arguments_match", "tool": "nope", "fields": {"a": "b"}}), "there is no tool 'nope'"),
        (_with(assertion={"type": "group_loaded", "group": "waterin"}), "there is no tool group 'waterin'; did you mean 'watering'"),
        (_with(assertion={"type": "tool_called", "tool": "watering_set_schedule", "arguments": {"tiem": "07:00"}}), "can end ok"),
        (_with(assertion={"type": "tool_called", "tool": "watering_set_schedule", "arguments": {"time": 750}}), "can end ok"),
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


@pytest.mark.parametrize(
    "place",
    [
        lambda checks: {"final_judge": {"check": checks}},
        lambda checks: {"final_judge": {"Checks": checks}},
        lambda checks: {"final_judge": {"judge": {"checks": checks}}},
        lambda checks: {"final_judges": {"checks": checks}},
        lambda checks: {"checks": checks},
        lambda checks: {"final_judge": {"answer_checks": checks}},
        lambda checks: {"final_judge": {"assertions": checks}},
        lambda checks: {"final": {"checks": checks}},
        lambda checks: {"environment": {"final_judge": {"checks": checks}}},
        lambda checks: {"assistant_generation": {"checks": checks}},
        lambda checks: {"judge": {"in_loop": {"checks": checks}}},
        lambda checks: {"environment": {"checks": checks}},
    ],
)
def test_checks_in_a_place_that_nothing_reads_are_refused(place):
    with pytest.raises(ValueError, match="is not read: an answer's checks go in final_judge.checks"):
        checks_of(place([SAYS_TIME]))


def test_a_check_block_left_empty_or_in_a_list_is_refused():
    with pytest.raises(ValueError, match="at least one check"):
        checks_of({"final_judge": {"checks": None}})
    with pytest.raises(ValueError, match="must be a mapping, not a list"):
        checks_of({"final_judge": [{"checks": [SAYS_TIME]}]})


def test_the_repos_own_scenarios_have_no_checks_out_of_place():
    loader = ScenarioLoader(SCENARIOS)
    assert loader.scenarios
    for key in loader.scenarios:
        checks_of(loader.get_scenario(key))


def _filled(assertion, environment, tool_schema=None):
    return filled_checks(
        {"final_judge": {"checks": _with(assertion=assertion)}}, template_vars={}, task_context={}, environment_config=environment,
        tool_schema=tool_schema,
    )


def test_without_tool_loading_a_name_is_looked_up_in_the_schema_and_the_allowed_tools():
    schema = {"tools": {"files": [{"name": "delete"}]}}
    for name in ("files_delete", "archive"):
        assert _filled({"type": "tool_not_called", "tool": name}, {"allowed_tools": ["archive"]}, schema)
    for known in ({}, {"allowed_tools": ["archive"]}):
        with pytest.raises(ValueError, match="there is no tool 'file_delete' in the environment's tool schema or allowed_tools"):
            _filled({"type": "tool_not_called", "tool": "file_delete"}, known, schema)
    with pytest.raises(ValueError, match="requires a tool_loading block"):
        _filled({"type": "group_loaded", "group": "watering"}, {})
    # Calls are recorded under the full name, so the bare one would match nothing.
    with pytest.raises(ValueError, match="did you mean 'files_delete'.* list it in environment.allowed_tools"):
        _filled({"type": "tool_not_called", "tool": "delete"}, {}, schema)
    assert _filled({"type": "tool_not_called", "tool": "delete"}, {"allowed_tools": ["delete"]}, schema)


def _one_tool(**schema):
    tools = {"find": {"description": "Find.", "parameters": {"type": "object", **schema}}}
    return {"tool_loading": {
        "loader": {"name": "load_tool_group"}, "starting_tools": ["find"], "tools": tools,
        "groups": {"more": {"description": "More.", "tools": ["add"]}},
    }}


def _find(**arguments):
    return {"type": "tool_called", "tool": "find", "arguments": arguments}


TWO = {"id": {"type": "string"}, "limit": {"type": "integer"}}


@pytest.mark.parametrize(
    ("schema", "arguments"),
    [
        ({"properties": TWO, "required": ["id"]}, {"limit": 3}),
        ({"properties": TWO, "anyOf": [{"required": ["id"]}, {"required": ["name"]}]}, {"limit": 3}),
        ({"oneOf": [{"properties": {"id": {"type": "string"}}}, {"properties": {"name": {"type": "string"}}}]}, {"name": "a"}),
        ({"properties": TWO, "anyOf": [{"properties": {"name": {"type": "string"}}}, {"required": ["id"]}]}, {"name": "a"}),
        ({"properties": TWO, "minProperties": 2}, {"limit": 3}),
        ({"properties": TWO, "dependentRequired": {"limit": ["id"]}}, {"limit": 3}),
        ({"properties": {"limit": {"$ref": "#/$defs/n"}}, "$defs": {"n": {"type": "integer"}}}, {"limit": 3}),
        ({"properties": TWO, "additionalProperties": True}, {"other": 3}),
        # Null means that the call leaves it out.
        ({"properties": TWO}, {"limit": None}),
    ],
)
def test_a_check_may_name_some_of_a_calls_arguments(schema, arguments):
    environment = _one_tool(**schema)
    environment["tool_loading"]["tools"]["add"] = {"description": "Add."}
    assert _filled(_find(**arguments), environment)


@pytest.mark.parametrize(
    ("schema", "arguments"),
    [
        ({"properties": TWO}, {"limt": 3}),
        ({"properties": TWO, "additionalProperties": False}, {"limt": 3}),
        ({"properties": TWO, "anyOf": [{"required": ["id"]}]}, {"limit": "3"}),
        ({"properties": {"limit": {"$ref": "#/$defs/n"}}, "$defs": {"n": {"type": "integer"}}}, {"limit": "3"}),
    ],
)
def test_an_argument_that_no_call_can_have_is_refused(schema, arguments):
    environment = _one_tool(**schema)
    environment["tool_loading"]["tools"]["add"] = {"description": "Add."}
    with pytest.raises(ValueError, match="can end ok"):
        _filled(_find(**arguments), environment)


@pytest.mark.parametrize("name", ["set_schedule", "wateringSetSchedule", "watering_schedule_set", "raed"])
def test_a_tool_that_is_not_there_is_refused_however_far_off_its_name_is(name):
    # Else tool_not_called would pass every answer, also one that called the tool that was meant.
    environment = ScenarioLoader(SCENARIOS).get_scenario(NATIVE_SCENARIO)["environment"]
    with pytest.raises(ValueError, match=f"there is no tool '{name}' in tool_loading"):
        _filled({"type": "tool_not_called", "tool": name}, environment)


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"checks": _with(id=" ")}, "id must be a non-empty text"),
        # A model writes the environment, so only what is in the scenario can be looked at yet.
        ({"checks": _with(id=" "), "environment_mode": "hybrid"}, "id must be a non-empty text"),
        ({"checks": _with(assertion={"type": "final_text_contains_any", "texts": ["{task_tiem}"]})}, "nothing fills"),
        ({"checks": _with(assertion={"type": "tool_called", "tool": "nope"})}, "there is no tool 'nope'"),
        ({"loop": {"enabled": False}}, "the loop is off"),
    ],
)
def test_a_bad_check_in_any_scenario_stops_the_batch_at_the_start(monkeypatch, changes, message):
    loader = ScenarioLoader(SCENARIOS)
    scenario = loader.get_scenario(NATIVE_SCENARIO)
    environment = {**scenario["environment"], "loop": changes.get("loop") or scenario["environment"]["loop"]}
    scenario = {
        **scenario, "environment": environment, "environment_mode": changes.get("environment_mode", "provided"),
        "final_judge": {"checks": changes.get("checks") or [SAYS_TIME]},
    }
    generator = SynthChatGenerator(
        config_dir=ROOT / "SynthChat" / "config", scenarios_dir=SCENARIOS, rubrics_dir=ROOT / "SynthChat" / "rubrics", llm_client=None,
        engine=None, environment_validator=EnvironmentValidator(backend="local"), enable_stage_validation=False,
    )
    monkeypatch.setattr(generator.scenario_loader, "get_scenario", lambda key: scenario if key == "second" else loader.get_scenario(key))
    generator.check_targets({"tool_loading_garden_watering": 1})
    with pytest.raises(ValueError, match=rf"\[second\] .*{message}"):
        generator.check_targets({"tool_loading_garden_watering": 1, "second": 1})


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


def test_a_check_that_raises_could_not_run(session, monkeypatch):
    def raises(_):
        raise OSError("disk on fire")

    monkeypatch.setattr(session.runtime, "exists", raises)
    assert session.run_check({"type": "path_exists", "path": "budget.md"}) == ("error", "OSError: disk on fire")


MOMENT = datetime.datetime(2026, 12, 22, 10, tzinfo=datetime.timezone.utc)


@pytest.mark.parametrize(
    ("kind", "written", "value", "result"),
    [
        # The same moment in another time zone.
        ("equals", "2026-12-22T12:00:00+02:00", MOMENT, "pass"),
        ("contains", "2026-12-22T12:00:00+02:00", MOMENT, "pass"),
        ("contains", "[2026-12-22T12:00:00+02:00]", MOMENT, "pass"),
        ("contains", "2026-12-22", "2026-12-22", "pass"),
        ("contains", "[2026-12-22]", "2026-12-22", "pass"),
        ("contains", "2026-12-22", datetime.date(2026, 12, 22), "pass"),
        ("contains", "2026-12-23", "2026-12-22", "fail"),
        # Part of a date is no date.
        ("contains", "2026-12-22", "1", "fail"),
        ("contains", "2026-12-22", 1, "fail"),
        ("contains", "2026-12-22", "", "fail"),
        # The text of a number in a list.
        ("contains", "[2024, 2025]", "2024", "pass"),
        ("contains", "[2024, 2025]", "202", "fail"),
        ("contains", "[yes]", "True", "fail"),
    ],
)
def test_dates_and_numbers_in_front_matter(kind, written, value, result):
    environment = {"fixture": {"files": {"bill.md": f"---\ndue: {written}\n---\n"}}}
    session = EnvironmentValidator(backend="local").start_session(system_prompt="", environment_config=environment)
    try:
        assertion = {"type": f"frontmatter_field_{kind}", "path": "bill.md", "field": "due", "value": value}
        assert session.run_check(assertion)[0] == result
    finally:
        session.close()


def test_a_tool_call_holds_a_date_as_text():
    session = EnvironmentValidator(backend="local").start_session(system_prompt="", environment_config={})
    session.executed_tools.append(ExecutedToolCall(name="book", arguments={"day": "2026-12-22"}))
    check = {"type": "tool_called", "tool": "book", "arguments": {"day": datetime.date(2026, 12, 22)}}
    try:
        assert session.run_check(check)[0] == "pass"
        assert session.run_check({**check, "arguments": {"day": datetime.date(2026, 12, 23)}})[0] == "fail"
    finally:
        session.close()


def test_every_assertion_that_can_run_has_its_keys_written_down(session):
    source = (ROOT / "shared" / "environments" / "validator.py").read_text(encoding="utf-8")
    body = source[source.index("def _run_assertions"):source.index("SESSION_ASSERTION_TYPES = ")]
    in_files = {name for name in ASSERTION_KEYS if f'"{name}"' in body}
    assert set(ASSERTION_KEYS) - in_files == SESSION_ASSERTION_TYPES - {"final_text_flags"}
    assert {line.split('"')[1] for line in body.splitlines() if line.strip().startswith("if atype == ")} <= in_files
    assert FINAL_TEXT_ASSERTION_TYPES <= set(ASSERTION_KEYS) | {"final_text_flags"}
    assert assertion_problem({"type": "frontmatter_field_equals", "path": "a.md", "field": "done", "value": False}) is None
