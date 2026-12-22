"""Mid-conversation starts and best-path scoring for tool-loading episodes.

An episode can start part-way through a conversation: scripted earlier turns
(``environment.history``) are replayed through the real environment first, so
some tool groups are already loaded. Those turns set the start state and are
never scored. A scenario can also state its best path, and the summary
reports how close the live turns came to it.
"""

from __future__ import annotations

import json

import pytest

from shared.environments import EnvironmentValidator
from shared.environments.history import (
    EnvironmentHistoryError,
    parse_history,
    replay_history_step,
    replay_prompt_history,
)
from shared.environments.tool_loading import ToolLoadingConfig, ToolLoadingConfigError, event_counts

SCHEDULE_SCHEMA = {
    "type": "object",
    "properties": {"bed": {"type": "string"}, "time": {"type": "string"}},
    "required": ["bed", "time"],
    "additionalProperties": False,
}

HISTORY = [
    {"user": "Which crops are in bed-1?"},
    {"tool_calls": [{"name": "load_tool_group", "arguments": {"group": "planting"}}]},
    {"tool_calls": [{"name": "planting_list", "arguments": {"bed": "bed-1"}}]},
    {"assistant": "Bed-1 has tomato and basil."},
]


def _environment(history=HISTORY, **tool_loading_overrides):
    tool_loading = {
        "loader": {"name": "load_tool_group"},
        "starting_tools": ["beds_list"],
        "groups": {
            "watering": {"description": "Change watering schedules.", "tools": ["watering_set"]},
            "planting": {"description": "Record crops.", "tools": ["planting_list"]},
        },
        "tools": {
            "beds_list": {"description": "List beds.", "parameters": {"type": "object", "properties": {}}},
            "watering_set": {"description": "Set a schedule.", "parameters": SCHEDULE_SCHEMA, "simulated_output": "saved"},
            "planting_list": {
                "description": "List crops in a bed.",
                "parameters": {"type": "object", "properties": {"bed": {"type": "string"}}, "required": ["bed"]},
                "simulated_output": '["tomato", "basil"]',
            },
        },
        "expected_groups": ["watering"],
    }
    tool_loading.update(tool_loading_overrides)
    environment = {
        "loop": {"mode": "agentic"},
        "tool_loading": tool_loading,
        "assertions": [{"type": "tool_called", "tool": "planting_list"}],
    }
    if history is not None:
        environment["history"] = history
    return environment


def _call(name, args, call_id="call_1"):
    return {"id": call_id, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}


def _response(*calls):
    return {"content": None, "tool_calls": list(calls)}


def _start(environment):
    """Start a session and replay its history the way the episode runner does."""
    session = EnvironmentValidator(backend="local").start_session(system_prompt="", environment_config=environment)
    follow_ups = []
    for step in parse_history(environment):
        if step["role"] == "assistant":
            follow_ups.append(replay_history_step(session, step["message"], "json"))
    return session, follow_ups


# ---------------------------------------------------------------------------
# History config
# ---------------------------------------------------------------------------


def test_history_parses_into_user_and_assistant_steps():
    steps = parse_history(_environment())
    assert [step["role"] for step in steps] == ["user", "assistant", "assistant", "assistant"]
    load = steps[1]["message"]
    assert load["content"] is None
    assert load["tool_calls"][0]["function"] == {"name": "load_tool_group", "arguments": '{"group": "planting"}'}
    assert steps[3]["message"] == {"role": "assistant", "content": "Bed-1 has tomato and basil."}
    assert parse_history({"loop": {}}) == []
    assert parse_history(None) == []


@pytest.mark.parametrize(
    "history, message",
    [
        ([], "non-empty list"),
        ({"user": "hi"}, "non-empty list"),
        ([{"assistant": "hello"}], "must start with a user turn"),
        ([{"user": "hi", "assistant": "x"}], "exactly one key"),
        ([{"system": "x"}], "exactly one key"),
        ([{"user": "  "}], "non-empty text"),
        ([{"user": "hi"}, {"tool_calls": []}], "non-empty list of calls"),
        ([{"user": "hi"}, {"tool_calls": [{"name": "x", "args": {}}]}], "unknown keys: args"),
        ([{"user": "hi"}, {"tool_calls": [{"arguments": {}}]}], "name must be a tool name"),
        ([{"user": "hi"}, {"tool_calls": [{"name": "x", "arguments": "a=1"}]}], "arguments must be a mapping"),
    ],
)
def test_malformed_history_fails_naming_the_problem(history, message):
    with pytest.raises(EnvironmentHistoryError, match=message):
        parse_history({"history": history})


# ---------------------------------------------------------------------------
# Replay and start state
# ---------------------------------------------------------------------------


def test_history_loads_set_the_start_state_and_are_not_scored():
    session, follow_ups = _start(_environment())
    try:
        # Each replayed tool-call turn is followed by its real tool results.
        assert len(follow_ups) == 3
        assert follow_ups[0][0]["role"] == "user" and "Loaded tool group" in follow_ups[0][0]["content"]
        assert "tomato" in follow_ups[1][0]["content"]
        assert follow_ups[2] == []  # text-only turn runs nothing
        assert session.tool_loading.start_loaded == ["planting"]
        assert session.steps == [] and session.executed_tools == [] and session.issues == []
        assert len(session.history_steps) == 2

        # A tool from the group loaded earlier is callable on the first live turn.
        step = session.execute_response(_response(_call("planting_list", {"bed": "bed-2"})))
        assert step.turn_index == 1
        assert step.executed_tools[0].status == "ok"

        summary = session.finalize().tool_loading
        assert summary["start_loaded_groups"] == ["planting"]
        assert [event["kind"] for event in summary["history_events"]] == ["load"]
        assert summary["history_events"][0]["history"] is True
        assert summary["events"] == []
        assert sum(summary["counts"].values()) == 0
    finally:
        session.close()


def test_loading_a_group_that_is_already_loaded_is_a_needless_load():
    session, _ = _start(_environment())
    try:
        session.execute_response(_response(_call("load_tool_group", {"group": "planting"})))
        summary = session.finalize().tool_loading
        assert summary["counts"]["needless_load"] == 1
        assert summary["counts"]["wrong_group"] == 0
    finally:
        session.close()


def test_history_calls_do_not_satisfy_live_assertions_or_count_as_live_calls():
    session, _ = _start(_environment())
    try:
        result = session.finalize()
        # planting_list ran only in the history: the live episode has not called it.
        assert result.passed is False
        assert any("planting_list" in issue.message for issue in result.issues)
        assert result.episode_trace.total_tool_calls == 0
    finally:
        session.close()


def test_history_loads_are_never_judged_against_the_live_task():
    # planting is not one of expected_groups, yet loading it earlier is fine.
    session, _ = _start(_environment(expected_groups=["watering"]))
    try:
        assert session.tool_loading.history_events[0].kind == "load"
        assert session.tool_loading.events == []
    finally:
        session.close()


@pytest.mark.parametrize(
    "history, message",
    [
        (
            [{"user": "hi"}, {"tool_calls": [{"name": "planting_list", "arguments": {"bed": "bed-1"}}]}],
            "step 1 did not replay cleanly.*not loaded",
        ),
        (
            [
                {"user": "hi"},
                {"tool_calls": [{"name": "load_tool_group", "arguments": {"group": "planting"}}]},
                {"tool_calls": [{"name": "load_tool_group", "arguments": {"group": "planting"}}]},
            ],
            "step 2 did not replay cleanly.*already loaded",
        ),
        (
            [{"user": "hi"}, {"tool_calls": [{"name": "load_tool_group", "arguments": {"group": "nope"}}]}],
            "does not exist",
        ),
    ],
)
def test_a_history_that_does_not_replay_cleanly_fails_loudly(history, message):
    with pytest.raises(EnvironmentHistoryError, match=message):
        _start(_environment(history=history))


# ---------------------------------------------------------------------------
# Groups loaded before anything the episode shows
# ---------------------------------------------------------------------------

EARLIER_TALK = [
    {"user": "Which crops are in bed-1?"},
    {"tool_calls": [{"name": "planting_list", "arguments": {"bed": "bed-1"}}]},
    {"assistant": "Bed-1 has tomato and basil."},
]


def _names(tool_list):
    return [tool["function"]["name"] for tool in tool_list]


def test_loaded_groups_are_callable_at_once_and_follow_the_loader_in_the_given_order():
    environment = _environment(
        history=None, loaded_groups=["planting", "watering"], presentation={"delivery": "tool_list"}
    )
    session, _ = _start(environment)
    try:
        assert _names(session.tool_loading.tool_list()) == ["beds_list", "load_tool_group", "planting_list", "watering_set"]
        step = session.execute_response(_response(_call("watering_set", {"bed": "bed-2", "time": "07:00"})))
        assert step.executed_tools[0].status == "ok"
    finally:
        session.close()


def test_earlier_turns_can_use_a_loaded_group_without_showing_its_load():
    session, follow_ups = _start(_environment(history=EARLIER_TALK, loaded_groups=["planting"]))
    try:
        assert "tomato" in follow_ups[0][0]["content"]
        summary = session.finalize().tool_loading
        assert summary["start_loaded_groups"] == ["planting"]
        assert summary["history_events"] == [] and summary["events"] == []
    finally:
        session.close()


def test_groups_the_history_loads_come_after_the_loaded_ones_and_none_is_loaded_twice():
    watering = [{"user": "hi"}, {"tool_calls": [{"name": "load_tool_group", "arguments": {"group": "watering"}}]}]
    session, _ = _start(_environment(history=watering, loaded_groups=["planting"]))
    try:
        assert session.tool_loading.start_loaded == ["planting", "watering"]
    finally:
        session.close()
    with pytest.raises(EnvironmentHistoryError, match="already loaded"):
        _start(_environment(loaded_groups=["planting"]))


def test_the_catalogue_shows_loaded_tools_as_callable_and_is_unchanged_without_any():
    plain = ToolLoadingConfig.from_environment_config(_environment()).render_catalogue()
    empty = ToolLoadingConfig.from_environment_config(_environment(loaded_groups=[])).render_catalogue()
    loaded = ToolLoadingConfig.from_environment_config(_environment(loaded_groups=["planting"])).render_catalogue()
    assert empty == plain and '"planting_list"' not in plain
    assert '"planting_list"' in loaded.split("More tools are available")[0]


def test_the_catalogue_shows_a_tool_that_loaded_groups_share_once():
    environment = _environment(loaded_groups=["planting", "watering"])
    environment["tool_loading"]["groups"]["watering"]["tools"] = ["watering_set", "planting_list"]
    callable_now = ToolLoadingConfig.from_environment_config(environment).render_catalogue().split("More tools are available")[0]
    assert [callable_now.count(f'"{tool}"') for tool in ("beds_list", "planting_list", "watering_set")] == [1, 1, 1]


@pytest.mark.parametrize(
    "loaded_groups, message",
    [
        (["planting", "nope"], "loaded_groups names unknown group 'nope'"),
        (["planting", "planting"], "loaded_groups lists 'planting' twice"),
        ("planting", "loaded_groups must be a list of names"),
        ({"planting": True}, "loaded_groups must be a list of names"),
        (None, "loaded_groups must be a list of names"),
        ([3], "loaded_groups must contain non-empty strings"),
    ],
)
def test_malformed_loaded_groups_fail_naming_the_problem(loaded_groups, message):
    with pytest.raises(ToolLoadingConfigError, match=message):
        ToolLoadingConfig.from_environment_config(_environment(loaded_groups=loaded_groups))


# What the model did, and what the summary must say about it. The episode
# starts with planting loaded and the task needs planting and watering.
SET = ("watering_set", {"bed": "bed-2", "time": "07:00"})
LOAD_WATERING = ("load_tool_group", {"group": "watering"})
LIST_CROPS = ("planting_list", {"bed": "bed-2"})
GRADED = {
    "used what was there and loaded the rest": ([LIST_CROPS, LOAD_WATERING, SET], ["planting"], {"load": 1}, []),
    "did not use what was there": ([LOAD_WATERING, SET], [], {"load": 1}, []),
    "never loaded what it needed": ([LIST_CROPS], ["planting"], {}, ["watering"]),
    "loaded again what was there": (
        [("load_tool_group", {"group": "planting"}), LIST_CROPS], ["planting"], {"needless_load": 1}, ["watering"],
    ),
    "loaded something it did not need": (
        [("load_tool_group", {"group": "tools_shed"})], [], {"wrong_group": 1}, ["watering"],
    ),
    "a refused call is no use": ([("planting_list", {})], [], {"wrong_arguments": 1}, ["watering"]),
}


@pytest.mark.parametrize("earlier", ["loaded_groups", "history"])
@pytest.mark.parametrize(("calls", "used", "counts", "missing"), GRADED.values(), ids=GRADED)
def test_a_grader_can_tell_what_the_model_did_with_the_groups(calls, used, counts, missing, earlier):
    start = {"history": None, "loaded_groups": ["planting"]} if earlier == "loaded_groups" else {}
    environment = _environment(expected_groups=["planting", "watering"], **start)
    environment["tool_loading"]["groups"]["tools_shed"] = {"description": "Borrow tools.", "tools": ["shed_borrow"]}
    environment["tool_loading"]["tools"]["shed_borrow"] = {"description": "Borrow a tool."}
    session, _ = _start(environment)
    try:
        for call in calls:
            session.execute_response(_response(_call(*call)))
        summary = session.finalize().tool_loading
    finally:
        session.close()
    assert summary["start_loaded_groups"] == ["planting"]
    assert summary["start_groups_used"] == used
    assert {kind: count for kind, count in summary["counts"].items() if count} == counts
    assert summary["efficiency"]["required_loads"] == ["watering"]
    assert summary["efficiency"]["missing_loads"] == missing


def test_a_call_that_failed_while_running_is_no_use_of_a_group():
    environment = _environment(history=None, loaded_groups=["planting"])
    # A real read of a file that isn't there: the arguments are fine, the call still fails.
    environment["tool_loading"]["tools"]["planting_list"] = {
        "description": "Read a bed's crop list.",
        "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]},
        "action": "read",
    }
    session, _ = _start(environment)
    try:
        session.execute_response(_response(_call("planting_list", {"path": "bed-9.md"})))
        assert [call.status for call in session.executed_tools] == ["error"]
        assert session.finalize().tool_loading["start_groups_used"] == []
    finally:
        session.close()


def test_a_cold_start_says_nothing_about_groups_at_the_start():
    session, _ = _start(_environment(history=None, loaded_groups=[]))
    try:
        summary = session.finalize().tool_loading
        assert not {"start_loaded_groups", "start_groups_used", "history_events"} & set(summary)
    finally:
        session.close()


def test_history_cannot_be_replayed_after_a_live_turn():
    session, _ = _start(_environment(history=None))
    try:
        session.execute_response(_response(_call("beds_list", {})))
        with pytest.raises(RuntimeError, match="before the first live turn"):
            session.execute_history_response(_response(_call("beds_list", {})))
    finally:
        session.close()


def test_prompt_history_replays_and_checks_tool_results():
    environment = _environment()
    reference, follow_ups = _start(environment)
    reference.close()
    steps = parse_history(environment)
    prompt = [{"role": "system", "content": "S"}]
    for step, follow in zip(steps, [None, *follow_ups]):
        if step["role"] == "user":
            prompt.append(dict(step))
        else:
            prompt.append(dict(step["message"]))
            prompt.extend(follow)
    prompt.append({"role": "user", "content": "Now water bed-2 at 07:00."})

    session = EnvironmentValidator(backend="local").start_session(system_prompt="", environment_config=environment)
    try:
        assert replay_prompt_history(session, prompt, "json") == 2
        assert session.tool_loading.start_loaded == ["planting"]
    finally:
        session.close()

    tampered = [dict(message) for message in prompt]
    assert "tomato" in tampered[5]["content"]
    tampered[5]["content"] = tampered[5]["content"].replace("tomato", "carrot")
    session = EnvironmentValidator(backend="local").start_session(system_prompt="", environment_config=environment)
    try:
        with pytest.raises(EnvironmentHistoryError, match="does not match the environment"):
            replay_prompt_history(session, tampered, "json")
    finally:
        session.close()


# ---------------------------------------------------------------------------
# Best path and efficiency
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "best_path, message",
    [
        ({"tool_calls": -1}, "whole number"),
        ({"tool_calls": "2"}, "whole number"),
        ({"tool_calls": True}, "whole number"),
        ({"calls": 2}, "not a recognised key"),
        (["tool_calls"], "must be a mapping"),
    ],
)
def test_malformed_best_path_fails_naming_the_key(best_path, message):
    block = _environment()["tool_loading"]
    block["best_path"] = best_path
    with pytest.raises(ToolLoadingConfigError, match=message):
        ToolLoadingConfig.from_mapping(block)


def test_efficiency_against_the_best_path_counts_only_live_turns():
    # Best path from this start state: load watering, then set the schedule.
    session, _ = _start(_environment(best_path={"tool_calls": 2}))
    try:
        session.execute_response(_response(_call("watering_set", {"bed": "bed-2", "time": "07:00"})))  # before load
        session.execute_response(_response(_call("load_tool_group", {"group": "watering"})))
        session.execute_response(_response(_call("watering_set", {"bed": "bed-2", "time": "07:00"})))
        summary = session.finalize().tool_loading
        assert summary["efficiency"] == {
            "extra_loads": 0,
            "blocked_calls": 1,
            "required_loads": ["watering"],
            "missing_loads": [],
            "tool_calls": 3,
            "best_tool_calls": 2,
            "excess_tool_calls": 1,
            "score": pytest.approx(0.6667),
        }
        counts = event_counts(summary)
        assert counts["excess_tool_calls"] == 1
        assert counts["missing_load"] == 0
        assert counts["call_before_load"] == 1
    finally:
        session.close()


def test_best_path_run_scores_one_and_groups_loaded_earlier_are_not_required():
    session, _ = _start(_environment(expected_groups=["planting", "watering"], best_path={"tool_calls": 2}))
    try:
        session.execute_response(_response(_call("load_tool_group", {"group": "watering"})))
        session.execute_response(_response(_call("watering_set", {"bed": "bed-2", "time": "07:00"})))
        efficiency = session.finalize().tool_loading["efficiency"]
        assert efficiency["required_loads"] == ["watering"]
        assert efficiency["missing_loads"] == []
        assert efficiency["excess_tool_calls"] == 0
        assert efficiency["score"] == 1.0
    finally:
        session.close()


def test_missing_loads_are_reported_when_a_needed_group_is_never_loaded():
    session, _ = _start(_environment(history=None, best_path={"tool_calls": 0}))
    try:
        session.execute_response(_response(_call("beds_list", {})))
        summary = session.finalize().tool_loading
        assert summary["efficiency"]["missing_loads"] == ["watering"]
        assert summary["efficiency"]["score"] == 0.0
        assert "start_loaded_groups" not in summary
        assert event_counts(summary)["missing_load"] == 1
    finally:
        session.close()


def test_no_efficiency_block_without_expected_groups_or_best_path():
    environment = _environment(history=None)
    environment["tool_loading"].pop("expected_groups")
    session, _ = _start(environment)
    try:
        summary = session.finalize().tool_loading
        assert "efficiency" not in summary
        assert event_counts(summary)["excess_tool_calls"] == 0
    finally:
        session.close()
