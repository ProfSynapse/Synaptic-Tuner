"""Started thinking: the native teacher starts its thinking at chosen points, and rows never keep the opening."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_tool_list_reasoning import NATIVE_REPLIES, SCENARIO_KEY, SCENARIOS, USER, _native_call, _row  # noqa: E402
from test_tool_loading_generation import fake_openai_server  # noqa: E402

from SynthChat.agentic.started_thinking import StartedThinking, StartedThinkingConfig  # noqa: E402
from SynthChat.generator import ScenarioLoader, SynthChatGenerator  # noqa: E402
from SynthChat.scripts import project_rollout_datasets as proj  # noqa: E402
from shared.environments import EnvironmentValidator  # noqa: E402
from shared.llm.providers.lmstudio import LMStudioClient  # noqa: E402

OPENINGS = ["Let me go over this first.", "Before I act, a quick look at where things stand."]
LOAD = _native_call("load_tool_group", {"group": "watering"}, "call_a")
SET = _native_call("watering_set_schedule", {"bed": "bed-2", "time": "07:00", "minutes": 10}, "call_b")
DONE = "Done: bed-2 is watered every morning at 07:00 for 10 minutes."


def _config(**overrides):
    return {"at": ["new_request", "after_error", "first_change", "final_answer"], "openings": OPENINGS,
            "change_tools": ["watering_set_schedule"], **overrides}


def _generate(replies, started):
    with fake_openai_server([USER, *replies]) as (port, requests_seen, pending):
        generator = SynthChatGenerator(
            config_dir=ROOT / "SynthChat" / "config",
            scenarios_dir=SCENARIOS,
            rubrics_dir=ROOT / "SynthChat" / "rubrics",
            llm_client=LMStudioClient(host="127.0.0.1", port=port, model="local-test-model"),
            engine=None,
            environment_validator=EnvironmentValidator(backend="local"),
            enable_stage_validation=False,
        )
        scenario = ScenarioLoader(SCENARIOS).get_scenario(SCENARIO_KEY)
        scenario = {**scenario, "assistant_generation": {**scenario["assistant_generation"], "started_thinking": started}}
        result = generator.generate_single(scenario_key=SCENARIO_KEY, scenario=scenario, max_iterations=1, randomize_params=False)
    return result, [request["body"] for request in requests_seen[1:]], pending


def _steps(result):
    return [turn for turn in result.example["conversation_trace"] if turn["kind"] == "assistant_response"]


def test_each_point_is_started_and_the_rows_keep_only_what_follows_the_opening():
    replies = [
        # new_request: started at once.
        {"content": "The bed needs watering at 07:00. I need the watering group.</think>", "tool_calls": [LOAD]},
        # The first change comes back with empty thinking: discarded before it runs...
        {"content": "", "reasoning_content": "", "tool_calls": [SET]},
        # ...and asked again with the thinking started.
        {"content": "Bed-2, 07:00, 10 minutes, as asked.</think>", "tool_calls": [SET]},
        # A final answer after two tool steps with empty thinking: discarded, asked again.
        {"content": DONE, "reasoning_content": ""},
        {"content": f"Both steps worked.</think>\n\n{DONE}"},
    ]
    result, bodies, pending = _generate(replies, _config())
    assert pending == [] and result.success is True and result.stage_failures == []

    prefixes = [body["messages"][-1] for body in bodies if body["messages"][-1]["role"] == "assistant"]
    assert len(bodies) == 5 and len(prefixes) == 3
    for prefix in prefixes:
        assert prefix["content"].startswith("<think>\n") and prefix["content"][len("<think>\n"):] in OPENINGS
    # The discarded change never ran: the schedule was set once.
    tool_results = [t for t in result.example["conversation_trace"] if t["kind"] == "tool_result"]
    assert len(tool_results) == 2

    steps = _steps(result)
    assert [s["raw"]["reasoning_content"] for s in steps] == [
        "The bed needs watering at 07:00. I need the watering group.",
        "Bed-2, 07:00, 10 minutes, as asked.",
        "Both steps worked.",
    ]
    assert steps[-1]["raw"]["content"] == DONE
    assert all("</think>" not in (s["raw"]["content"] or "") for s in steps)

    summary = result.example["metadata"]["environment"]["native_teacher"]
    started = summary["started_thinking"]
    assert summary["requests"] == 5 and summary["steps"] == 3
    assert started["started"] == 3 and started["asked_again"] == 2 and started["failures"] == 0
    assert [s["point"] for s in started["steps"]] == ["new_request", "first_change", "final_answer"]
    assert started["steps"][1]["discarded_calls"] == ["watering_set_schedule"]
    assert started["steps"][2]["discarded_text"] is True
    assert all(s["reads_alone"] for s in started["steps"])

    # No opening anywhere a row is built from, nor in the projected training rows.
    saved = json.dumps([result.example["conversations"], result.example["conversation_trace"]])
    rows = proj._build_sft_turn_rows(Path("run.jsonl"), 0, _row(result))
    assert rows
    for opening in OPENINGS:
        assert opening not in saved
        assert all(opening not in json.dumps(row) for row in rows)


def test_a_change_that_already_thinks_is_not_asked_again():
    replies = [NATIVE_REPLIES[0],
               {"content": "", "reasoning_content": "Set it as asked.", "tool_calls": [SET]},
               NATIVE_REPLIES[2]]
    result, bodies, pending = _generate(replies, _config(at=["first_change"]))
    assert pending == [] and result.success is True
    assert len(bodies) == 3 and all(body["messages"][-1]["role"] != "assistant" for body in bodies)
    assert result.example["metadata"]["environment"]["native_teacher"]["started_thinking"]["started"] == 0


def test_a_step_after_an_error_is_started():
    replies = [
        NATIVE_REPLIES[0],
        {"content": "", "reasoning_content": "",
         "tool_calls": [_native_call("watering_set_schedule", {"bed": "bed-2", "time": "7am", "minutes": 10}, "call_x")]},
        {"content": "The time has to be HH:MM.</think>", "tool_calls": [SET]},
        NATIVE_REPLIES[2],
    ]
    result, bodies, pending = _generate(replies, _config(at=["after_error"]))
    assert pending == [] and result.success is True
    assert bodies[2]["messages"][-1]["role"] == "assistant"
    assert [s["follows_detail"] for s in _steps(result)] == ["user", "load", "error", "result"]
    assert _steps(result)[2]["raw"]["reasoning_content"] == "The time has to be HH:MM."
    started = result.example["metadata"]["environment"]["native_teacher"]["started_thinking"]
    assert [(s["point"], s["asked_again"]) for s in started["steps"]] == [("after_error", False)]


LIST = _native_call("garden_list_beds", {}, "call_l")


def _started(result):
    return result.example["metadata"]["environment"]["native_teacher"]


def test_thinking_that_does_not_close_is_asked_again_and_closes_on_the_second_try():
    replies = [
        {"content": "I need the watering group, so I'll load it and then", "tool_calls": [LOAD]},
        {"content": "I need the watering group.</think>", "tool_calls": [LOAD]},
        {"content": "", "reasoning_content": "Now set it.", "tool_calls": [SET]},
        NATIVE_REPLIES[2],
    ]
    result, bodies, pending = _generate(replies, _config(at=["new_request"]))
    assert pending == [] and result.success is True and result.stage_failures == []
    first, second = bodies[0]["messages"][-1]["content"], bodies[1]["messages"][-1]["content"]
    assert first != second and first[len("<think>\n"):] in OPENINGS and second[len("<think>\n"):] in OPENINGS
    assert _steps(result)[0]["raw"]["reasoning_content"] == "I need the watering group."
    native = _started(result)
    step = native["started_thinking"]["steps"][0]
    assert step["retried_unclosed"] == {"reason": "no_tag", "chars": len(replies[0]["content"]), "opening": first[len("<think>\n"):]}
    assert step["opening"] == second[len("<think>\n"):]
    assert native["started_thinking"]["retried_unclosed"] == 1 and native["started_thinking"]["unclosed_reasons"]["no_tag"] == 1
    assert native["requests"] == 4 and native["steps"] == 3
    assert "and then" not in json.dumps([result.example["conversations"], result.example["conversation_trace"]])


def test_thinking_that_does_not_close_twice_fails_the_step_and_saves_no_text():
    replies = [
        {"content": "I need the watering group, so I'll load it and then", "tool_calls": [LOAD]},
        {"content": "Loading the group first, because", "finish_reason": "length"},
    ]
    result, _, pending = _generate(replies, _config(at=["new_request"]))
    assert pending == []
    assert result.success is False and "started_thinking_failed" in result.stage_failures
    step = _steps(result)[0]
    assert step["raw"]["content"] is None and step["raw"]["reasoning_content"] == ""
    saved = json.dumps(result.example["conversation_trace"])
    assert "and then" not in saved and "because" not in saved
    assert not [t for t in result.example["conversation_trace"] if t["kind"] == "tool_result"]
    record = _started(result)["started_thinking"]
    assert record["failures"] == 1 and record["steps"][0]["retried_unclosed"]["reason"] == "no_tag"
    assert "did not close twice (no_tag, then token_limit)" in record["steps"][0]["failure"]


def test_a_garbled_closing_tag_counts_as_unclosed_and_its_call_never_runs():
    replies = [
        # A wrong closing tag with a call that parses: discarded, and its call never runs.
        {"content": "List the beds first.\n</we>", "tool_calls": [LIST]},
        {"content": "I need the watering group.</think>", "tool_calls": [LOAD]},
        {"content": "", "reasoning_content": "Now set it.", "tool_calls": [SET]},
        NATIVE_REPLIES[2],
    ]
    result, _, pending = _generate(replies, _config(at=["new_request"]))
    assert pending == [] and result.success is True
    ran = [t for t in result.example["conversation_trace"] if t["kind"] == "tool_result"]
    assert [t["tool_call_id"] for t in ran] == ["call_a", "call_b"]  # never "call_l", the discarded call
    assert [c["function"]["name"] for c in _steps(result)[0]["raw"]["tool_calls"]] == ["load_tool_group"]
    step = _started(result)["started_thinking"]["steps"][0]
    assert step["retried_unclosed"]["reason"] == "garbled_tag"
    assert "List the beds first" not in json.dumps([result.example["conversations"], result.example["conversation_trace"]])


def test_empty_thinking_then_unclosed_then_closed_counts_every_request():
    replies = [
        NATIVE_REPLIES[0],
        # The first change with empty thinking: discarded, asked with the thinking started...
        {"content": "", "reasoning_content": "", "tool_calls": [SET]},
        # ...which does not close: asked once more, with a different opening...
        {"content": "Bed-2 at 07:00 for ten", "tool_calls": [SET]},
        # ...and closes.
        {"content": "Bed-2, 07:00, 10 minutes, as asked.</think>", "tool_calls": [SET]},
        NATIVE_REPLIES[2],
    ]
    result, bodies, pending = _generate(replies, _config(at=["first_change"]))
    assert pending == [] and result.success is True
    tool_results = [t for t in result.example["conversation_trace"] if t["kind"] == "tool_result"]
    assert len(tool_results) == 2  # the load and one schedule: neither discarded try ran
    native = _started(result)
    step = native["started_thinking"]["steps"][0]
    assert step["point"] == "first_change" and step["asked_again"] is True and step["discarded_calls"] == ["watering_set_schedule"]
    assert step["retried_unclosed"]["reason"] == "no_tag"
    assert native["requests"] == 5 and native["steps"] == 3 and len(bodies) == 5
    assert _steps(result)[1]["raw"]["reasoning_content"] == "Bed-2, 07:00, 10 minutes, as asked."


def test_why_a_try_counts_as_unclosed():
    started = StartedThinking(StartedThinkingConfig.from_mapping({"at": ["new_request"], "openings": ["x"]}), "k")
    assert started.read({"content": "half a thought", "finish_reason": "length"})[2] == "token_limit"
    assert started.read({"content": "a thought\n</we>", "finish_reason": "tool_calls"})[2] == "garbled_tag"
    assert started.read({"content": "a thought", "finish_reason": "stop"})[2] == "no_tag"
    assert started.read({"content": "a thought</think>The reply.", "finish_reason": "stop"}) == ("a thought", "The reply.", None)


def test_the_second_try_gets_a_different_opening():
    many = [f"Opening {n}." for n in range(6)]
    started = StartedThinking(StartedThinkingConfig.from_mapping({"at": ["new_request"], "openings": many}), "k")
    for turn in range(1, 10):
        first = started.opening(turn, "new_request")
        assert started.opening(turn, "new_request", avoid=first) != first
        assert started.opening(turn, "new_request", avoid=first) == started.opening(turn, "new_request", avoid=first)


# ---- the setting itself -----------------------------------------------------------


@pytest.mark.parametrize(
    "raw, problem",
    [
        ({"at": ["surprise"], "openings": ["x"]}, "at must be"),
        ({"at": ["new_request"], "openings": []}, "openings"),
        ({"at": ["first_change"], "openings": ["x"]}, "change_tools"),
        ({"at": ["after_error"], "openings": ["x"], "failed_results": [{"path": "result.code"}]}, "failed_results[0]"),
        ({"at": ["new_request"], "openings": ["x"], "colour": 1}, "unknown key"),
    ],
)
def test_a_bad_setting_is_refused(raw, problem):
    with pytest.raises(ValueError, match=problem.replace("[", r"\[").replace("]", r"\]")):
        StartedThinkingConfig.from_mapping(raw)


def test_a_completed_call_can_still_count_as_failed():
    config = StartedThinkingConfig.from_mapping({
        "at": ["after_error"], "openings": ["x"],
        "failed_results": [{"path": "outcome", "ok": ["completed"]}, {"path": "result.code", "ok": [None]}],
    })
    started = StartedThinking(config, "k")
    def after(content):
        return started.point_before([{"role": "user", "content": "u"}, {"role": "tool", "content": json.dumps(content)}], 2, False)
    assert after({"outcome": "completed", "result": {"code": "store_unavailable"}}) == "after_error"
    assert after({"outcome": "refused"}) == "after_error"
    assert after({"outcome": "completed", "result": {"code": None}}) is None
    assert after({"outcome": "completed", "result": {"text": "no code at all"}}) is None


def test_openings_repeat_for_the_same_row_and_vary_with_the_seed():
    many = [f"Opening {n}." for n in range(20)]
    pick = lambda seed, key: StartedThinking(StartedThinkingConfig.from_mapping({"at": ["new_request"], "openings": many, "seed": seed}), key).opening(3, "new_request")  # noqa: E731
    assert pick(0, "row-a") == pick(0, "row-a")
    assert len({pick(seed, "row-a") for seed in range(12)}) > 1
    assert len({pick(0, f"row-{n}") for n in range(12)}) > 1


def test_whether_the_rest_reads_without_the_opening_is_recorded():
    started = StartedThinking(StartedThinkingConfig.from_mapping({"at": ["new_request"], "openings": ["x"]}), "k")
    for thinking, alone in [("The report says 180 out.", True), ("and then the total.", False), ("-read from the top.", False), ("- First, the date.", True), ("1,420 matches.", True)]:
        started.record(turn_index=1, point="new_request", opening="x", asked_again=False, thinking=thinking, failure=None, discarded=None)
        assert started.steps[-1]["reads_alone"] is alone, thinking
