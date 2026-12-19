"""On-demand tool loading: config, gating, rendering and session records."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest
import yaml

from shared.environments import EnvironmentValidator
from shared.environments.tool_loading import (
    COUNT_KEYS,
    EVENT_KINDS,
    ToolLoadingConfig,
    ToolLoadingConfigError,
    ToolLoadingSession,
    event_counts,
)

ROOT = Path(__file__).resolve().parents[2]

SCHEDULE_SCHEMA = {
    "type": "object",
    "properties": {"bed": {"type": "string"}, "time": {"type": "string"}},
    "required": ["bed", "time"],
    "additionalProperties": False,
}


def _block(**overrides):
    block = {
        "loader": {"name": "load_tool_group"},
        "starting_tools": ["beds_list"],
        "groups": {
            "watering": {"description": "Change watering schedules.", "tools": ["watering_set"]},
            "planting": {"description": "Record crops.", "tools": ["planting_add"]},
        },
        "tools": {
            "beds_list": {
                "description": "List beds.",
                "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
                "simulated_output": "bed-1, bed-2",
            },
            "watering_set": {"description": "Set a schedule.", "parameters": SCHEDULE_SCHEMA, "simulated_output": "saved"},
            "planting_add": {
                "description": "Add a crop.",
                "parameters": {"type": "object", "properties": {"crop": {"type": "string"}}, "required": ["crop"]},
            },
        },
    }
    block.update(overrides)
    return block


def _env(**overrides):
    return {"loop": {"mode": "agentic"}, "tool_loading": _block(**overrides)}


def _call(name, args, call_id="call_1"):
    return {"id": call_id, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}


def _response(*calls):
    return {"content": None, "tool_calls": list(calls)}


@pytest.fixture
def validator():
    return EnvironmentValidator(backend="local")


def _session(validator, environment_config):
    return validator.start_session(system_prompt="", environment_config=environment_config)


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------


def test_absent_or_disabled_block_means_no_tool_loading(validator):
    assert ToolLoadingConfig.from_environment_config({}) is None
    assert ToolLoadingConfig.from_environment_config(None) is None
    assert ToolLoadingConfig.from_environment_config({"tool_loading": {**_block(), "enabled": False}}) is None
    session = _session(validator, {"loop": {"mode": "agentic"}})
    try:
        assert session.tool_loading is None
        step = session.execute_response(_response(_call("anything", {"path": "a.md"})))
        assert "tool_loading_events" not in step.to_dict()
        assert "context_messages" not in step.to_dict()
        assert "tool_loading" not in session.finalize().to_dict()
    finally:
        session.close()


@pytest.mark.parametrize(
    "mutate, message",
    [
        (lambda b: b.update(surprise=1), "tool_loading.surprise is not a recognised key"),
        (lambda b: b.update(external_executor={"argv": ["x"]}), "can only be enabled by the person"),
        (lambda b: b["loader"].update(command="x"), "can only be enabled by the person"),
        (lambda b: b["tools"].pop("planting_add"), "tool 'planting_add' has no schema"),
        (lambda b: b["starting_tools"].append("watering_set"), "is a starting tool and also in group"),
        (lambda b: b.update(expected_groups=["nope"]), "expected_groups names unknown group 'nope'"),
        (lambda b: b["tools"]["beds_list"].update(parameters={"type": "object", "properties": 5}), "not a valid JSON Schema"),
        (lambda b: b["groups"]["watering"].update(description="two\nlines"), "must be one line"),
        (lambda b: b["loader"].update(name="beds_list"), "collides with a tool"),
        (lambda b: b["loader"].pop("name"), "tool_loading.loader.name must be a non-empty string"),
        (lambda b: b.update(presentation={"delivery": "fax"}), "delivery must be"),
        (lambda b: b.update(presentation={"messages": {"nope": "x"}}), "messages.nope is not a recognised message"),
    ],
)
def test_malformed_config_fails_naming_the_key(mutate, message):
    block = copy.deepcopy(_block())
    mutate(block)
    with pytest.raises(ToolLoadingConfigError, match=message.replace("(", r"\(").replace(")", r"\)")):
        ToolLoadingConfig.from_mapping(block)


def test_malformed_config_fails_when_session_starts(validator):
    with pytest.raises(ToolLoadingConfigError):
        validator.start_session(system_prompt="", environment_config={"tool_loading": {"loader": {}}})


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------


def test_default_catalogue_lists_starting_schemas_and_one_line_per_group():
    config = ToolLoadingConfig.from_mapping(_block())
    catalogue = config.render_catalogue()
    lines = catalogue.splitlines()
    loader_line = json.loads(lines[1])
    assert loader_line["type"] == "function"
    assert loader_line["function"]["name"] == "load_tool_group"
    assert loader_line["function"]["parameters"]["required"] == ["group"]
    assert json.loads(lines[2])["function"]["name"] == "beds_list"
    assert "- watering: Change watering schedules." in lines
    assert "- planting: Record crops." in lines
    assert 'call load_tool_group with {"group": "<group>"}' in catalogue
    # Group tools are not shown until loaded.
    assert "watering_set" not in catalogue


def test_presentation_templates_and_styles_are_configurable():
    config = ToolLoadingConfig.from_mapping(
        _block(
            presentation={
                "schema_style": "plain",
                "json_layout": "indented",
                "catalogue_template": "NOW:\n{starting_tools}\nGROUPS ({groups_csv}) via {loader_name}/{group_argument}:\n{groups}",
                "group_line_template": "* {group} -- {description}",
                "loaded_template": "[{group}] {tool_names_csv}\n{tools}",
            }
        )
    )
    catalogue = config.render_catalogue()
    assert catalogue.startswith("NOW:\n[\n  {\n    \"name\": \"load_tool_group\"")
    assert "GROUPS (watering, planting) via load_tool_group/group:" in catalogue
    assert "* watering -- Change watering schedules." in catalogue
    loaded = config.render_loaded("watering", config.presentation.loaded_template)
    assert loaded.startswith("[watering] watering_set\n[")
    assert json.loads(loaded.split("\n", 1)[1]) == [
        {"name": "watering_set", "description": "Set a schedule.", "parameters": SCHEDULE_SCHEMA}
    ]


# ---------------------------------------------------------------------------
# Gate and session semantics
# ---------------------------------------------------------------------------


def test_load_then_use_from_next_turn(validator):
    session = _session(validator, _env())
    try:
        first = session.execute_response(_response(_call("load_tool_group", {"group": "watering"})))
        assert [tool.status for tool in first.executed_tools] == ["ok"]
        output = first.executed_tools[0].output
        assert output.startswith('Loaded tool group "watering". These tools can be called from your next turn:\n')
        schema_line = json.loads(output.splitlines()[1])
        assert schema_line["function"] == {"name": "watering_set", "description": "Set a schedule.", "parameters": SCHEDULE_SCHEMA}
        assert first.state_changed is True
        assert first.issues == []
        assert first.tool_loading_events == [{"kind": "load", "turn_index": 1, "tool": "load_tool_group", "group": "watering"}]
        assert session.tool_loading.callable_tools() == ["load_tool_group", "beds_list", "watering_set"]

        second = session.execute_response(_response(_call("watering_set", {"bed": "bed-2", "time": "07:00"})))
        assert [(tool.status, tool.output) for tool in second.executed_tools] == [("ok", "saved")]
        assert second.issues == []
    finally:
        session.close()


def test_call_before_load_is_a_recoverable_error_naming_the_fix(validator):
    session = _session(validator, _env())
    try:
        step = session.execute_response(_response(_call("watering_set", {"bed": "bed-2", "time": "07:00"})))
        record = step.executed_tools[0]
        assert record.status == "blocked"
        assert record.recoverable is True
        assert record.error == (
            'Tool "watering_set" is not loaded. It is in group "watering". Call load_tool_group with '
            '{"group": "watering"} first, then call "watering_set" on your next turn.'
        )
        assert [issue.code for issue in step.issues] == ["tool_loading.call_before_load"]
        assert step.recoverable_error is True and step.hard_error is False
    finally:
        session.close()


def test_tools_loaded_in_a_turn_are_not_callable_until_the_next(validator):
    session = _session(validator, _env())
    try:
        step = session.execute_response(
            _response(
                _call("load_tool_group", {"group": "watering"}, "c1"),
                _call("watering_set", {"bed": "bed-2", "time": "07:00"}, "c2"),
            )
        )
        assert [tool.status for tool in step.executed_tools] == ["ok", "blocked"]
        assert "which was loaded in this turn" in step.executed_tools[1].error
        assert [event["kind"] for event in step.tool_loading_events] == ["load", "call_before_load"]
        later = session.execute_response(_response(_call("watering_set", {"bed": "bed-2", "time": "07:00"})))
        assert later.executed_tools[0].status == "ok"
    finally:
        session.close()


def test_wrong_arguments_for_a_loaded_tool_and_for_the_loader(validator):
    session = _session(validator, _env())
    try:
        bad_loader = session.execute_response(_response(_call("load_tool_group", {"name": "watering"})))
        assert bad_loader.executed_tools[0].status == "error"
        assert "'group' is a required property" in bad_loader.executed_tools[0].error
        session.execute_response(_response(_call("load_tool_group", {"group": "watering"})))
        bad_tool = session.execute_response(_response(_call("watering_set", {"bed": "bed-2", "time": 7})))
        assert bad_tool.executed_tools[0].status == "error"
        assert bad_tool.executed_tools[0].error == (
            'Arguments for "watering_set" do not match its schema: time: 7 is not of type \'string\'. '
            'Fix the arguments and call "watering_set" again.'
        )
        counts = session.finalize().tool_loading["counts"]
        assert counts["wrong_arguments"] == 2
        assert counts["load"] == 1
    finally:
        session.close()


def test_unknown_tool_and_unknown_group(validator):
    session = _session(validator, _env())
    try:
        step = session.execute_response(
            _response(_call("compost_turn", {}, "c1"), _call("load_tool_group", {"group": "compost"}, "c2"))
        )
        unknown_tool, unknown_group = step.executed_tools
        assert unknown_tool.error == (
            'Tool "compost_turn" does not exist. Tools you can call now: load_tool_group, beds_list. '
            "Groups you can load with load_tool_group: watering, planting."
        )
        assert unknown_group.error == (
            'Tool group "compost" does not exist. Call load_tool_group with one of these groups: watering, planting.'
        )
        assert [issue.code for issue in step.issues] == ["tool_loading.unknown_tool", "tool_loading.unknown_group"]
    finally:
        session.close()


def test_wrong_group_and_needless_loads_are_recorded_separately(validator):
    session = _session(validator, _env(expected_groups=["watering"]))
    try:
        wrong = session.execute_response(_response(_call("load_tool_group", {"group": "planting"})))
        assert wrong.executed_tools[0].status == "ok"  # the load still happens
        assert [(issue.level, issue.code) for issue in wrong.issues] == [("warning", "tool_loading.wrong_group")]
        session.execute_response(_response(_call("load_tool_group", {"group": "watering"})))
        again = session.execute_response(_response(_call("load_tool_group", {"group": "watering"})))
        assert again.executed_tools[0].output == 'Tool group "watering" is already loaded. Its tools can be called now.'
        assert [issue.code for issue in again.issues] == ["tool_loading.needless_load"]
        summary = session.finalize().tool_loading
        assert summary["loaded_groups"] == ["planting", "watering"]
        assert summary["expected_groups"] == ["watering"]
        assert {kind: summary["counts"][kind] for kind in ("load", "wrong_group", "needless_load")} == {
            "load": 1,
            "wrong_group": 1,
            "needless_load": 1,
        }
        assert set(summary["counts"]) == set(EVENT_KINDS)
    finally:
        session.close()


def test_any_load_is_needless_when_the_task_needs_no_group(validator):
    session = _session(validator, _env(expected_groups=[]))
    try:
        step = session.execute_response(_response(_call("load_tool_group", {"group": "watering"})))
        assert [issue.code for issue in step.issues] == ["tool_loading.needless_load"]
    finally:
        session.close()


def test_loader_can_accept_several_groups_when_configured(validator):
    block = _block()
    block["loader"] = {"name": "load_tool_group", "group_argument": "groups", "allow_multiple": True}
    session = _session(validator, {"loop": {"mode": "agentic"}, "tool_loading": block})
    try:
        step = session.execute_response(_response(_call("load_tool_group", {"groups": ["watering", "planting"]})))
        output = step.executed_tools[0].output
        assert 'Loaded tool group "watering"' in output and 'Loaded tool group "planting"' in output
        assert session.tool_loading.loaded == ["watering", "planting"]
    finally:
        session.close()


def test_message_delivery_appends_schemas_as_a_separate_context_message(validator):
    session = _session(validator, _env(presentation={"delivery": "message"}))
    try:
        step = session.execute_response(_response(_call("load_tool_group", {"group": "watering"})))
        assert step.executed_tools[0].output == 'Loaded tool group "watering". Its tool schemas follow in the next message.'
        assert len(step.context_messages) == 1
        message = step.context_messages[0]
        assert message["role"] == "user"
        assert message["content"].startswith('Tools loaded from group "watering". They can be called from your next turn:\n')
        assert '"name": "watering_set"' in message["content"]
        assert step.to_dict()["context_messages"] == [message]
    finally:
        session.close()


def test_session_assertions_check_calls_and_loaded_groups(validator):
    environment = _env()
    environment["assertions"] = [
        {"type": "group_loaded", "group": "watering"},
        {"type": "tool_called", "tool": "watering_set", "arguments": {"bed": "bed-2"}},
    ]
    session = _session(validator, environment)
    try:
        assert session.finalize().passed is False
        session.execute_response(_response(_call("watering_set", {"bed": "bed-2", "time": "07:00"})))  # blocked
        session.execute_response(_response(_call("load_tool_group", {"group": "watering"})))
        preview = session.finalize()
        assert preview.passed is False
        assert [issue.code for issue in preview.issues if issue.level == "error"] == ["assertion_tool_called"]
        session.execute_response(_response(_call("watering_set", {"bed": "bed-2", "time": "07:00"})))
        result = session.finalize()
        assert result.passed is True
        assert result.assertions_run == 2
    finally:
        session.close()


def test_group_loaded_assertion_without_tool_loading_fails_clearly(validator):
    session = _session(validator, {"assertions": [{"type": "group_loaded", "group": "x"}]})
    try:
        result = session.finalize()
        assert result.passed is False
        assert "requires a tool_loading block" in result.issues[0].message
    finally:
        session.close()


def test_tool_with_action_hint_runs_through_the_runtime(validator):
    block = _block()
    block["groups"]["notes"] = {"description": "Write notes.", "tools": ["notes_write"]}
    block["tools"]["notes_write"] = {
        "description": "Write a note.",
        "parameters": {
            "type": "object",
            "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
            "required": ["path", "content"],
        },
        "action": "write",
    }
    environment = {
        "loop": {"mode": "agentic"},
        # strict_schema would block tools missing from the global tool schema;
        # scenario-supplied schemas are authoritative for loaded tools.
        "execution": {"strict_schema": True},
        "tool_loading": block,
        "assertions": [{"type": "file_contains", "path": "notes/plan.md", "text": "water at 7"}],
    }
    session = _session(validator, environment)
    try:
        session.execute_response(_response(_call("load_tool_group", {"group": "notes"})))
        step = session.execute_response(_response(_call("notes_write", {"path": "notes/plan.md", "content": "water at 7"})))
        assert [(tool.status, tool.output) for tool in step.executed_tools] == [("ok", "written")]
        assert session.finalize().passed is True
    finally:
        session.close()


def test_result_records_are_usable_by_rewards_and_judges(validator):
    session = _session(validator, _env(expected_groups=["watering"]))
    try:
        session.execute_response(_response(_call("watering_set", {"bed": "bed-2", "time": "07:00"})))
        session.execute_response(_response(_call("load_tool_group", {"group": "planting"})))
        payload = session.finalize().to_dict()
        assert payload["tool_loading"]["counts"]["call_before_load"] == 1
        assert payload["tool_loading"]["counts"]["wrong_group"] == 1
        assert [event["kind"] for event in payload["tool_loading"]["events"]] == ["call_before_load", "wrong_group"]
        # Event counts plus the derived counts: watering was needed but never loaded.
        assert event_counts(payload["tool_loading"]) == {
            **payload["tool_loading"]["counts"],
            "missing_load": 1,
            "excess_tool_calls": 0,
        }
        assert event_counts(None) == {key: 0 for key in COUNT_KEYS}
        assert set(COUNT_KEYS) == {*EVENT_KINDS, "missing_load", "excess_tool_calls"}
        steps = payload["episode_trace"]["steps"]
        assert steps[0]["tool_loading_events"][0]["kind"] == "call_before_load"
    finally:
        session.close()


def test_session_state_is_per_session(validator):
    first = _session(validator, _env())
    second = _session(validator, _env())
    try:
        first.execute_response(_response(_call("load_tool_group", {"group": "watering"})))
        step = second.execute_response(_response(_call("watering_set", {"bed": "bed-2", "time": "07:00"})))
        assert step.executed_tools[0].status == "blocked"
    finally:
        first.close()
        second.close()


def test_direct_session_object_brackets_turns():
    state = ToolLoadingSession(ToolLoadingConfig.from_mapping(_block()))
    state.begin_turn(1)
    decision = state.gate("load_tool_group", {"group": "watering"})
    assert decision.record is not None and decision.record.status == "ok"
    assert state.callable_tools() == ["load_tool_group", "beds_list"]
    events, context = state.end_turn()
    assert [event["kind"] for event in events] == ["load"]
    assert context == []
    assert "watering_set" in state.callable_tools()


# ---------------------------------------------------------------------------
# Example scenario
# ---------------------------------------------------------------------------


def test_example_scenario_parses_and_runs_load_then_use(validator):
    data = yaml.safe_load((ROOT / "SynthChat" / "scenarios" / "tool_loading_example.yaml").read_text(encoding="utf-8"))
    scenario = data["scenarios"]["tool_loading_garden_watering"]
    environment = scenario["environment"]
    config = ToolLoadingConfig.from_environment_config(environment)
    assert config.expected_groups == ("watering",)
    assert "{tool_catalogue}" in scenario["prompts"]["assistant_system"]
    session = _session(validator, environment)
    try:
        session.execute_response(_response(_call("load_tool_group", {"group": "watering"})))
        session.execute_response(
            _response(_call("watering_set_schedule", {"bed": "bed-2", "time": "07:00", "minutes": 10}))
        )
        result = session.finalize()
        assert result.passed is True
        assert result.tool_loading["counts"]["load"] == 1
    finally:
        session.close()
