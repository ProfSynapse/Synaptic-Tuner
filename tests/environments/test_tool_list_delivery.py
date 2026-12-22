"""``delivery: tool_list``: loaded tools join the request's tool list.

The model request carries a real tool list. It starts with the starting tools
plus the loader, whose description is the catalogue; tools of a loaded group
are appended from the next step in load order. Loader results and "not
loaded" answers are compact JSON in tool-role messages; nothing goes in user
messages or the system prompt.
"""

from __future__ import annotations

import copy
import json

import pytest

from shared.agentic_loop import AgenticModelResponse, run_environment_episode
from shared.environments import EnvironmentValidator
from shared.environments.tool_loading import ToolLoadingConfig, ToolLoadingConfigError

FETCH_SCHEMA = {"type": "object", "properties": {"url": {"type": "string"}}, "required": ["url"], "additionalProperties": False}
PAGE_SCHEMA = {"type": "object", "properties": {"page": {"type": "string"}}, "required": ["page"], "additionalProperties": False}


def _block(**overrides):
    block = {
        "loader": {"name": "load_tools", "group_argument": "group", "description": "Load a group of tools by name."},
        "starting_tools": ["notes_search"],
        "groups": {
            "web": {"description": "Fetch and read web pages.", "tools": ["web_fetch", "page_read_saved"]},
            "documents": {"description": "Open and read saved documents.", "tools": ["doc_open", "page_read_saved"]},
        },
        "tools": {
            "notes_search": {"description": "Search notes.", "parameters": {"type": "object", "properties": {"query": {"type": "string"}}}, "simulated_output": "[]"},
            "web_fetch": {"description": "Fetch a URL.", "parameters": FETCH_SCHEMA, "simulated_output": "fetched"},
            "page_read_saved": {"description": "Read a saved page.", "parameters": PAGE_SCHEMA, "simulated_output": "page text"},
            "doc_open": {"description": "Open a document.", "parameters": PAGE_SCHEMA, "simulated_output": "doc text"},
        },
        "presentation": {"delivery": "tool_list"},
    }
    block.update(overrides)
    return block


def _env(**overrides):
    return {"loop": {"mode": "agentic"}, "tool_loading": _block(**overrides)}


def _call(name, args, call_id):
    return {"id": call_id, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}


def _response(*calls):
    return {"role": "assistant", "content": None, "tool_calls": list(calls)}


def _session(environment):
    return EnvironmentValidator(backend="local").start_session(system_prompt="", environment_config=environment)


def _names(tool_list):
    return [tool["function"]["name"] for tool in tool_list]


# ---------------------------------------------------------------------------
# Config and the tool list
# ---------------------------------------------------------------------------


def test_starting_list_is_starting_tools_then_loader_with_catalogue_description():
    config = ToolLoadingConfig.from_mapping(_block())
    session = _session(_env())
    try:
        tools = session.tool_loading.tool_list()
        assert _names(tools) == ["notes_search", "load_tools"]
        loader = tools[1]
        assert loader["type"] == "function"
        assert loader["function"]["description"] == (
            "Load a group of tools by name.\n"
            "- web: Fetch and read web pages.\n"
            "- documents: Open and read saved documents."
        )
        assert loader["function"]["parameters"] == {
            "type": "object",
            "properties": {"group": {"type": "string", "enum": ["web", "documents"]}},
            "required": ["group"],
            "additionalProperties": False,
        }
        assert config.presentation.delivery == "tool_list"
    finally:
        session.close()


def test_loader_group_argument_can_carry_its_own_description_in_key_order():
    block = _block()
    block["loader"]["group_description"] = "The group to load, exactly as listed."
    loader = ToolLoadingConfig.from_mapping(block).tool_list_loader()
    group = loader.parameters["properties"]["group"]
    assert group == {"type": "string", "enum": ["web", "documents"], "description": "The group to load, exactly as listed."}
    assert list(group) == ["type", "enum", "description"]
    assert json.dumps(loader.parameters, separators=(",", ":")).startswith(
        '{"type":"object","properties":{"group":{"type":"string","enum":["web","documents"],"description":"The group to load, exactly as listed."}}'
    )
    block["loader"]["group_description"] = "  "
    with pytest.raises(ToolLoadingConfigError, match="group_description must be a non-empty string"):
        ToolLoadingConfig.from_mapping(block)


def test_tool_list_rejects_multi_group_loads():
    block = _block()
    block["loader"]["allow_multiple"] = True
    with pytest.raises(ToolLoadingConfigError, match="tool_list delivery loads one group per call"):
        ToolLoadingConfig.from_mapping(block)


def test_a_tool_may_belong_to_several_groups_in_every_delivery():
    for delivery in ("tool_result", "message", "tool_list"):
        block = _block(presentation={"delivery": delivery})
        config = ToolLoadingConfig.from_mapping(block)
        assert config.group_of("page_read_saved") == "web"  # the first group that lists it


def test_starting_tool_still_cannot_also_be_in_a_group():
    block = copy.deepcopy(_block())
    block["groups"]["web"]["tools"].append("notes_search")
    with pytest.raises(ToolLoadingConfigError, match="is a starting tool and also in group"):
        ToolLoadingConfig.from_mapping(block)


# ---------------------------------------------------------------------------
# Gate answers
# ---------------------------------------------------------------------------


def test_load_answers_compact_json_and_extends_the_list_from_the_next_step():
    session = _session(_env())
    try:
        step = session.execute_response(_response(_call("load_tools", {"group": "web"}, "c1")))
        assert step.executed_tools[0].model_content == json.dumps(
            {"outcome": "completed", "result": {"group": "web", "tools": ["web_fetch", "page_read_saved"],
                                                "next": "Call these tools from your next step."}},
            separators=(",", ":"),
        )
        assert _names(session.tool_loading.tool_list()) == ["notes_search", "load_tools", "web_fetch", "page_read_saved"]
        again = session.execute_response(_response(_call("load_tools", {"group": "web"}, "c2")))
        payload = json.loads(again.executed_tools[0].model_content)
        assert payload["result"]["alreadyLoaded"] is True
        assert list(payload["result"]) == ["group", "tools", "alreadyLoaded", "next"]
    finally:
        session.close()


def test_loading_an_overlapping_group_adds_no_duplicates_and_keeps_order():
    session = _session(_env())
    try:
        session.execute_response(_response(_call("load_tools", {"group": "web"}, "c1")))
        session.execute_response(_response(_call("load_tools", {"group": "documents"}, "c2")))
        assert _names(session.tool_loading.tool_list()) == [
            "notes_search", "load_tools", "web_fetch", "page_read_saved", "doc_open",
        ]
    finally:
        session.close()


def test_call_before_load_names_the_first_group_and_does_not_run():
    session = _session(_env())
    try:
        step = session.execute_response(_response(_call("page_read_saved", {"page": "p1"}, "c1")))
        record = step.executed_tools[0]
        assert record.status == "blocked"
        assert record.model_content == (
            '{"outcome":"unavailable","error":"tool_not_loaded","group":"web",'
            '"instruction":"This tool is not loaded. Call load_tools with {\\"group\\":\\"web\\"}, '
            'then call this tool again."}'
        )
        assert [event["kind"] for event in step.tool_loading_events] == ["call_before_load"]
    finally:
        session.close()


def test_a_tool_loaded_through_either_group_is_callable():
    session = _session(_env())
    try:
        session.execute_response(_response(_call("load_tools", {"group": "documents"}, "c1")))
        step = session.execute_response(_response(_call("page_read_saved", {"page": "p1"}, "c2")))
        assert (step.executed_tools[0].status, step.executed_tools[0].output) == ("ok", "page text")
    finally:
        session.close()


def test_unknown_tool_answer():
    session = _session(_env())
    try:
        step = session.execute_response(_response(_call("compost_turn", {}, "c1")))
        assert step.executed_tools[0].model_content == '{"outcome":"unavailable","error":"unknown_tool"}'
    finally:
        session.close()


EDIT_SCHEMA = {
    "type": "object",
    "properties": {
        "doc": {"type": "string"},
        "edits": {
            "type": "array",
            "minItems": 1,
            "items": {
                "type": "object",
                "properties": {"find": {"type": "string"}, "replace": {"type": "string"}},
                "required": ["find", "replace"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["doc", "edits"],
    "additionalProperties": False,
}


def _answer(session, name, args, call_id="c9"):
    return session.execute_response(_response(_call(name, args, call_id))).executed_tools[0].model_content


@pytest.mark.parametrize(
    "args, answer",
    [
        ({}, '{"outcome":"validation_failed","error":"invalid_arguments","problems":[{"path":"/group","code":"required"}]}'),
        (
            {"group": "web", "x": 1},
            '{"outcome":"validation_failed","error":"invalid_arguments","problems":[{"path":"","code":"additionalProperties"}]}',
        ),
        ({"group": 3}, '{"outcome":"validation_failed","error":"invalid_arguments","problems":[{"path":"/group","code":"type"}]}'),
        (
            {"groups": "web"},
            '{"outcome":"validation_failed","error":"invalid_arguments","problems":'
            '[{"path":"/group","code":"required"},{"path":"","code":"additionalProperties"}]}',
        ),
        # An unknown group is caught by the loader's enum, like any other argument problem.
        ({"group": "compost"}, '{"outcome":"validation_failed","error":"invalid_arguments","problems":[{"path":"/group","code":"enum"}]}'),
    ],
)
def test_loader_argument_answers_match_the_problem_format(args, answer):
    session = _session(_env())
    try:
        assert _answer(session, "load_tools", args) == answer
    finally:
        session.close()


def test_unknown_group_is_still_scored_as_unknown_group():
    session = _session(_env())
    try:
        step = session.execute_response(_response(_call("load_tools", {"group": "compost"}, "c1")))
        assert [issue.code for issue in step.issues] == ["tool_loading.unknown_group"]
        missing = session.execute_response(_response(_call("load_tools", {}, "c2")))
        assert [issue.code for issue in missing.issues] == ["tool_loading.wrong_arguments"]
    finally:
        session.close()


def _edit_env():
    block = _block()
    block["groups"]["documents"]["tools"].append("doc_edit")
    block["tools"]["doc_edit"] = {"description": "Edit a document.", "parameters": EDIT_SCHEMA, "simulated_output": "ok"}
    return {"loop": {"mode": "agentic"}, "tool_loading": block}


@pytest.mark.parametrize(
    "args, problems",
    [
        ({"doc": "d", "edits": [{"find": "a"}]}, [{"path": "/edits/0/replace", "code": "required"}]),
        ({"doc": "d", "edits": [{"find": "a", "replace": "b", "extra": 1}]}, [{"path": "/edits/0", "code": "additionalProperties"}]),
        ({"doc": "d", "edits": []}, [{"path": "/edits", "code": "minItems"}]),
        ({"doc": 1, "edits": "x"}, [{"path": "/doc", "code": "type"}, {"path": "/edits", "code": "type"}]),
        (
            {"edits": [{}, {"find": 1, "replace": "b", "z": 0}], "q": 1},
            [
                {"path": "/doc", "code": "required"},
                {"path": "", "code": "additionalProperties"},
                {"path": "/edits/0/find", "code": "required"},
                {"path": "/edits/0/replace", "code": "required"},
                {"path": "/edits/1", "code": "additionalProperties"},
                {"path": "/edits/1/find", "code": "type"},
            ],
        ),
    ],
)
def test_tool_argument_problems_follow_the_order_and_paths(args, problems):
    session = _session(_edit_env())
    try:
        session.execute_response(_response(_call("load_tools", {"group": "documents"}, "c1")))
        answer = json.loads(_answer(session, "doc_edit", args))
        assert answer == {"outcome": "validation_failed", "error": "invalid_arguments", "problems": problems}
        assert list(answer) == ["outcome", "error", "problems"]
        assert all(list(item) == ["path", "code"] for item in answer["problems"])
    finally:
        session.close()


def test_problems_shown_are_capped_at_eight_by_default_without_duplicates():
    schema = {
        "type": "object",
        "properties": {f"p{i}": {"type": "string"} for i in range(12)},
        "required": [f"p{i}" for i in range(12)],
    }
    block = _block()
    block["tools"]["notes_search"]["parameters"] = schema
    session = _session({"loop": {"mode": "agentic"}, "tool_loading": block})
    try:
        problems = json.loads(_answer(session, "notes_search", {}))["problems"]
    finally:
        session.close()
    assert problems == [{"path": f"/p{i}", "code": "required"} for i in range(8)]


def test_any_of_and_one_of_report_one_entry_at_the_value_after_its_other_problems():
    from shared.environments.tool_loading import _problem_list

    op = {
        "anyOf": [
            {"type": "object", "properties": {"insert": {"type": "string"}}, "required": ["insert"], "additionalProperties": False},
            {"type": "object", "properties": {"delete": {"type": "integer"}}, "required": ["delete"], "additionalProperties": False},
        ]
    }
    schema = {"type": "object", "properties": {"ops": {"type": "array", "minItems": 2, "items": op}}, "required": ["ops"]}
    assert _problem_list(schema, {"ops": [{"insert": "a"}, {"delete": 1}]}) == []
    assert _problem_list(schema, {"ops": [{"move": 1}]}) == [
        {"path": "/ops", "code": "minItems"},
        {"path": "/ops/0", "code": "anyOf"},
    ]
    one_of = {"type": "object", "properties": {"v": {"oneOf": [{"type": "integer"}, {"type": "number"}]}}}
    assert _problem_list(one_of, {"v": 1}) == [{"path": "/v", "code": "oneOf"}]  # matches both
    assert _problem_list(one_of, {"v": 1.5}) == []
    assert _problem_list(one_of, {"v": "x"}) == [{"path": "/v", "code": "oneOf"}]
    with_type = {"type": "object", "properties": {"v": {"type": "string", "minLength": 2, "anyOf": [{"pattern": "^a"}, {"pattern": "^b"}]}}}
    assert _problem_list(with_type, {"v": "c"}) == [{"path": "/v", "code": "minLength"}, {"path": "/v", "code": "anyOf"}]


def test_scalar_keywords_follow_a_fixed_order_and_unique_items_is_not_reported():
    from shared.environments.tool_loading import _problem_list

    schema = {
        "type": "object",
        "properties": {
            "n": {"type": "number", "multipleOf": 5, "maximum": 3, "minimum": 10, "enum": [20]},
            "s": {"type": "string", "pattern": "^z", "maxLength": 1, "minLength": 5, "const": "zzzzz"},
            "tags": {"type": "array", "uniqueItems": True, "maxItems": 1},
        },
    }
    assert _problem_list(schema, {"n": 7, "s": "ab"}) == [
        {"path": "/n", "code": "enum"},
        {"path": "/n", "code": "minimum"},
        {"path": "/n", "code": "maximum"},
        {"path": "/n", "code": "multipleOf"},
        {"path": "/s", "code": "const"},
        {"path": "/s", "code": "minLength"},
        {"path": "/s", "code": "maxLength"},
        {"path": "/s", "code": "pattern"},
    ]
    assert _problem_list(schema, {"tags": ["a", "a"]}) == [{"path": "/tags", "code": "maxItems"}]
    assert _problem_list(schema, {"tags": ["a"] * 1}) == []
    assert _problem_list({"type": "array", "uniqueItems": True}, ["a", "a"]) == []


def test_arguments_failing_a_keyword_the_checker_cannot_name_omit_problems():
    from shared.environments.tool_loading import _problem_list

    schema = {"type": "object", "properties": {"a": {"type": "string"}}, "dependentRequired": {"a": ["b"]}}
    assert _problem_list(schema, {"a": "x"}) == []
    block = _block()
    block["tools"]["web_fetch"]["parameters"] = schema
    session = _session({"loop": {"mode": "agentic"}, "tool_loading": block})
    try:
        session.execute_response(_response(_call("load_tools", {"group": "web"}, "c1")))
        assert _answer(session, "web_fetch", {"a": "x"}) == '{"outcome":"validation_failed","error":"invalid_arguments"}'
    finally:
        session.close()


def test_repeated_load_answer_key_order():
    session = _session(_env())
    try:
        session.execute_response(_response(_call("load_tools", {"group": "web"}, "c1")))
        assert _answer(session, "load_tools", {"group": "web"}) == (
            '{"outcome":"completed","result":{"group":"web","tools":["web_fetch","page_read_saved"],'
            '"alreadyLoaded":true,"next":"Call these tools from your next step."}}'
        )
    finally:
        session.close()


def test_answer_texts_are_configurable_templates():
    session = _session(_env(presentation={
        "delivery": "tool_list",
        "messages": {
            "tool_list_next": "Use them next.",
            "tool_list_not_loaded": "Load {group} with {loader_name} {loader_args} first.",
        },
    }))
    try:
        blocked = session.execute_response(_response(_call("web_fetch", {"url": "u"}, "c1")))
        assert json.loads(blocked.executed_tools[0].model_content)["instruction"] == (
            'Load web with load_tools {"group":"web"} first.'
        )
        loaded = session.execute_response(_response(_call("load_tools", {"group": "web"}, "c2")))
        assert json.loads(loaded.executed_tools[0].model_content)["result"]["next"] == "Use them next."
    finally:
        session.close()


def test_other_deliveries_set_no_model_content():
    session = _session(_env(presentation={"delivery": "tool_result"}))
    try:
        step = session.execute_response(_response(_call("load_tools", {"group": "web"}, "c1")))
        assert step.executed_tools[0].model_content is None
        assert "model_content" not in step.executed_tools[0].to_dict()
        assert session.tool_loading.tool_list() is None
    finally:
        session.close()


# ---------------------------------------------------------------------------
# The episode loop in tool_list mode
# ---------------------------------------------------------------------------


SCRIPT = [
    _response(_call("load_tools", {"group": "web"}, "call_1")),
    _response(_call("web_fetch", {"url": "https://example.test"}, "call_2")),
    {"role": "assistant", "content": "The page says hello.", "tool_calls": None},
]


def test_episode_uses_native_tool_messages_and_records_the_list_per_turn():
    environment = _env()
    environment["assertions"] = [{"type": "tool_called", "tool": "web_fetch"}]
    seen = []
    session = _session(environment)
    try:
        episode = run_environment_episode(
            initial_messages=[{"role": "system", "content": "S"}, {"role": "user", "content": "Fetch it."}],
            session=session,
            respond=lambda messages, turn: (seen.append([dict(m) for m in messages]), AgenticModelResponse(message=SCRIPT[turn - 1]))[1],
            validate=lambda message: {"passed": True, "tool_calls": message.get("tool_calls") or []},
            max_turns=4,
            stop_on_environment_pass=True,
            continue_on_execution_error=True,
            require_final_text_after_pass=True,
            final_text_prompt="FINAL",
        )
    finally:
        session.close()

    assert episode.stop_reason == "environment_passed_final_text"
    assert episode.environment_result.passed is True
    roles = [message["role"] for message in episode.messages]
    assert roles == ["system", "user", "assistant", "tool", "assistant", "tool", "assistant"]
    load_result = episode.messages[3]
    assert load_result["tool_call_id"] == "call_1"
    assert json.loads(load_result["content"])["outcome"] == "completed"
    assert episode.messages[5] == {"role": "tool", "tool_call_id": "call_2", "content": "fetched"}
    assert episode.messages[2]["tool_calls"][0]["id"] == "call_1"
    # No result, feedback or final-text request in user messages.
    assert [m for m in episode.messages if m["role"] == "user"] == [{"role": "user", "content": "Fetch it."}]
    # The teacher still sees the final-text request on its last turn only.
    assert seen[2][-1] == {"role": "user", "content": "FINAL"}
    assert all(m.get("content") != "FINAL" for m in seen[1])

    assistant_entries = [entry for entry in episode.conversation_trace if entry["kind"] == "assistant_response"]
    assert [_names(entry["tools"]) for entry in assistant_entries] == [
        ["notes_search", "load_tools"],
        ["notes_search", "load_tools", "web_fetch", "page_read_saved"],
        ["notes_search", "load_tools", "web_fetch", "page_read_saved"],
    ]
    kinds = [entry["kind"] for entry in episode.conversation_trace]
    assert "tool_feedback" not in kinds and "final_text_request" not in kinds
    assert kinds.count("tool_result") == 2


def test_overlapping_groups_in_the_default_delivery():
    session = _session(_env(presentation={"delivery": "tool_result"}))
    try:
        blocked = session.execute_response(_response(_call("page_read_saved", {"page": "p"}, "c1")))
        assert 'It is in group "web"' in blocked.executed_tools[0].error
        session.execute_response(_response(_call("load_tools", {"group": "web"}, "c2")))
        redundant = session.execute_response(_response(_call("load_tools", {"group": "documents"}, "c3")))
        assert [event["kind"] for event in redundant.tool_loading_events] == ["load"]
        assert session.tool_loading.callable_tools() == [
            "load_tools", "notes_search", "web_fetch", "page_read_saved", "doc_open",
        ]
    finally:
        session.close()


def test_loading_a_group_whose_tools_are_all_available_is_needless():
    block = _block()
    block["groups"]["saved"] = {"description": "Read saved pages.", "tools": ["page_read_saved"]}
    session = _session({"loop": {"mode": "agentic"}, "tool_loading": block})
    try:
        session.execute_response(_response(_call("load_tools", {"group": "web"}, "c1")))
        step = session.execute_response(_response(_call("load_tools", {"group": "saved"}, "c2")))
        assert [event["kind"] for event in step.tool_loading_events] == ["needless_load"]
        assert _names(session.tool_loading.tool_list()) == ["notes_search", "load_tools", "web_fetch", "page_read_saved"]
    finally:
        session.close()
