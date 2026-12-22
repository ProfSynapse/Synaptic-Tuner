"""Tool answers chosen by a call's arguments, and answers that load groups.

A simulated tool can answer differently per argument value (``answers``),
falling back to ``simulated_output``. An answer may also load groups, as an
application's skill activation can load the tools that skill needs.
"""

from __future__ import annotations

import copy
import json

import pytest

from shared.environments import EnvironmentValidator
from shared.environments.tool_loading import ToolLoadingConfig, ToolLoadingConfigError

READ_SCHEMA = {
    "type": "object",
    "properties": {"name": {"type": "string"}, "path": {"type": "string"}},
    "required": ["name", "path"],
    "additionalProperties": False,
}
NAME_SCHEMA = {"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"], "additionalProperties": False}
TEXT_SCHEMA = {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"], "additionalProperties": False}


def _block(delivery="tool_list", **overrides):
    block = {
        "loader": {"name": "load_tools"},
        "starting_tools": ["guide_open", "guide_read_file"],
        "groups": {
            "drawing": {"description": "Make drawings.", "tools": ["drawing_create"]},
            "notes": {"description": "Write notes.", "tools": ["note_add"]},
        },
        "tools": {
            "guide_open": {
                "description": "Open a guide by name.",
                "parameters": NAME_SCHEMA,
                "simulated_output": '{"outcome":"unavailable","error":"not_found"}',
                "answers": [{"arguments": {"name": "drawing"}, "output": {"outcome": "completed", "result": {"name": "drawing"}}, "loads": ["drawing"]}],
            },
            "guide_read_file": {
                "description": "Read one file of a guide.",
                "parameters": READ_SCHEMA,
                "simulated_output": '{"outcome":"validation_failed","error":"invalid_path"}',
                "answers": [
                    {"arguments": {"name": "drawing", "path": "steps.md"}, "output": "steps text"},
                    {"arguments": {"name": "drawing", "path": "colours.md"}, "output": "colours text"},
                ],
            },
            "drawing_create": {"description": "Create a drawing.", "parameters": TEXT_SCHEMA, "simulated_output": "drawn"},
            "note_add": {"description": "Add a note.", "parameters": TEXT_SCHEMA},
        },
        "presentation": {"delivery": delivery},
    }
    block.update(overrides)
    return block


def _env(delivery="tool_list", **overrides):
    return {"loop": {"mode": "agentic"}, "tool_loading": _block(delivery, **overrides)}


def _call(name, args, call_id="call_1"):
    return {"id": call_id, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}


def _response(*calls):
    return {"role": "assistant", "content": None, "tool_calls": list(calls)}


def _session(environment):
    return EnvironmentValidator(backend="local").start_session(system_prompt="", environment_config=environment)


def _names(tool_list):
    return [tool["function"]["name"] for tool in tool_list]


def test_answer_is_chosen_by_arguments_with_simulated_output_as_fallback():
    session = _session(_env())
    try:
        step = session.execute_response(
            _response(
                _call("guide_read_file", {"name": "drawing", "path": "colours.md"}, "c1"),
                _call("guide_read_file", {"name": "drawing", "path": "steps.md"}, "c2"),
                _call("guide_read_file", {"name": "drawing", "path": "missing.md"}, "c3"),
            )
        )
        assert [tool.output for tool in step.executed_tools] == [
            "colours text",
            "steps text",
            '{"outcome":"validation_failed","error":"invalid_path"}',
        ]
    finally:
        session.close()


def test_first_matching_answer_wins_and_empty_arguments_match_any_call():
    block = _block()
    block["tools"]["note_add"]["answers"] = [
        {"arguments": {"text": "milk"}, "output": "milk added"},
        {"output": "added"},
        {"arguments": {"text": "eggs"}, "output": "never used"},
    ]
    config = ToolLoadingConfig.from_mapping(block)
    spec = config.tools["note_add"]
    assert spec.answer_for({"text": "milk"}).output == "milk added"
    assert spec.answer_for({"text": "eggs"}).output == "added"


def test_tool_without_answers_or_output_still_answers_the_default():
    block = _block()
    block["groups"].pop("notes")
    block["starting_tools"].append("note_add")
    session = _session({"loop": {"mode": "agentic"}, "tool_loading": block})
    try:
        step = session.execute_response(_response(_call("note_add", {"text": "milk"})))
        assert step.executed_tools[0].output == "simulated"
    finally:
        session.close()


def test_answer_that_loads_a_group_extends_the_tool_list_from_the_next_step():
    session = _session(_env())
    try:
        step = session.execute_response(_response(_call("guide_open", {"name": "drawing"})))
        assert step.executed_tools[0].output == '{"outcome": "completed", "result": {"name": "drawing"}}'
        assert step.tool_loading_events == [{"kind": "load", "turn_index": 1, "tool": "guide_open", "group": "drawing"}]
        assert step.issues == []
        assert _names(session.tool_loading.tool_list()) == ["guide_open", "guide_read_file", "load_tools", "drawing_create"]

        used = session.execute_response(_response(_call("drawing_create", {"text": "a cat"})))
        assert [(tool.status, tool.output) for tool in used.executed_tools] == [("ok", "drawn")]

        # Loading it again with the loader is a needless load.
        again = session.execute_response(_response(_call("load_tools", {"group": "drawing"})))
        assert [event["kind"] for event in again.tool_loading_events] == ["needless_load"]
    finally:
        session.close()


def test_group_loaded_by_an_answer_is_not_callable_in_the_same_step():
    session = _session(_env())
    try:
        step = session.execute_response(
            _response(
                _call("guide_open", {"name": "drawing"}, "c1"),
                _call("drawing_create", {"text": "a cat"}, "c2"),
            )
        )
        assert [tool.status for tool in step.executed_tools] == ["ok", "blocked"]
        assert [event["kind"] for event in step.tool_loading_events] == ["load", "call_before_load"]
    finally:
        session.close()


def test_answer_for_an_already_loaded_group_loads_nothing_and_is_not_needless():
    session = _session(_env())
    try:
        session.execute_response(_response(_call("load_tools", {"group": "drawing"})))
        step = session.execute_response(_response(_call("guide_open", {"name": "drawing"})))
        assert step.tool_loading_events == []
        assert step.issues == []
        assert session.tool_loading.loaded == ["drawing"]
    finally:
        session.close()


def test_unmatched_answer_loads_nothing():
    session = _session(_env())
    try:
        step = session.execute_response(_response(_call("guide_open", {"name": "knitting"})))
        assert step.executed_tools[0].output == '{"outcome":"unavailable","error":"not_found"}'
        assert step.tool_loading_events == []
        session.execute_response(_response(_call("note_add", {"text": "x"})))
        assert session.tool_loading.loaded == []
    finally:
        session.close()


def test_answer_loads_count_toward_the_groups_a_task_needs():
    session = _session(_env(expected_groups=["drawing"], best_path={"tool_calls": 2}))
    try:
        session.execute_response(_response(_call("guide_open", {"name": "drawing"})))
        session.execute_response(_response(_call("drawing_create", {"text": "a cat"})))
        efficiency = session.tool_loading.summary(session.executed_tools)["efficiency"]
        assert efficiency["missing_loads"] == []
        assert efficiency["extra_loads"] == 0
        assert efficiency["excess_tool_calls"] == 0
    finally:
        session.close()


def test_answer_loads_in_tool_result_delivery_append_the_group_schemas():
    session = _session(_env("tool_result"))
    try:
        step = session.execute_response(_response(_call("guide_open", {"name": "drawing"})))
        output = step.executed_tools[0].output
        first, rest = output.split("\n\n", 1)
        assert first == '{"outcome": "completed", "result": {"name": "drawing"}}'
        assert rest.startswith('Loaded tool group "drawing".')
        assert '"name": "drawing_create"' in rest
    finally:
        session.close()


def test_answer_loads_in_message_delivery_add_a_context_message():
    session = _session(_env("message"))
    try:
        step = session.execute_response(_response(_call("guide_open", {"name": "drawing"})))
        assert step.executed_tools[0].output == '{"outcome": "completed", "result": {"name": "drawing"}}'
        assert len(step.context_messages) == 1
        assert '"name": "drawing_create"' in step.context_messages[0]["content"]
    finally:
        session.close()


@pytest.mark.parametrize(
    "mutate, message",
    [
        (lambda b: b["tools"]["guide_open"]["answers"][0].update(loads=["painting"]), "answers\\[0\\].loads names unknown group 'painting'"),
        (lambda b: b["tools"]["guide_open"]["answers"][0].pop("output"), "answers\\[0\\].output is required"),
        (lambda b: b["tools"]["guide_open"]["answers"][0].update(when={}), "answers\\[0\\].when is not a recognised key"),
        (lambda b: b["tools"]["guide_open"].update(answers=[]), "answers must be a non-empty list"),
        (lambda b: b["tools"]["guide_open"]["answers"][0].update(arguments=["name"]), "arguments must map argument names"),
        (lambda b: b["tools"]["guide_open"].update(action="read"), "answers and action cannot both be set"),
        (lambda b: b["tools"]["guide_open"]["answers"][0].update(command="x"), "command execution can only be enabled"),
    ],
)
def test_malformed_answers_fail_naming_the_key(mutate, message):
    block = copy.deepcopy(_block())
    mutate(block)
    with pytest.raises(ToolLoadingConfigError, match=message):
        ToolLoadingConfig.from_mapping(block)
