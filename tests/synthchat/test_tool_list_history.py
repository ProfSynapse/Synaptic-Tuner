"""Mid-conversation starts in the tool_list format.

The replayed history is native: each earlier tool call is an assistant
``tool_calls`` message followed by one ``tool`` message per call, carrying the
same compact answer a live call gets. The first live request's tool list
already includes the groups the history loaded. Per-turn rows keep the
history as context and never train it; with the real Qwen3.5 template, the
history's assistant turns (before the new user message) render without think
blocks and the loss covers only the target step.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tests" / "synthchat"))

from test_tool_list_reasoning import _tokenizer  # noqa: E402
from test_tool_loading_generation import fake_openai_server  # noqa: E402

from SynthChat.generator import ScenarioLoader, SynthChatGenerator  # noqa: E402
from SynthChat.scripts import project_rollout_datasets as proj  # noqa: E402
from shared.agentic_loop import AgenticModelResponse, run_environment_episode  # noqa: E402
from shared.environments import EnvironmentValidator  # noqa: E402
from shared.environments.history import EnvironmentHistoryError, parse_history  # noqa: E402
from shared.llm.providers.lmstudio import LMStudioClient  # noqa: E402
from shared.sft_preprocessing import materialize_sft_example  # noqa: E402

SCENARIOS = ROOT / "SynthChat" / "scenarios"
SCENARIO_KEY = "tool_loading_garden_midstream_tool_list"
USER = "Great, I've planted lettuce in bed-2. Please record it and water bed-2 every morning at 07:00 for 10 minutes."
LOADED_PLANTING = (
    '{"outcome":"completed","result":{"group":"planting","tools":["planting_list_crops","planting_add_crop"],'
    '"next":"Call these tools from your next step."}}'
)


def _call(name, args, call_id):
    return {"type": "function", "id": call_id, "function": {"name": name, "arguments": json.dumps(args)}}


NATIVE_REPLIES = [
    {"content": "", "reasoning_content": "Planting is loaded already; record the lettuce first.",
     "tool_calls": [_call("planting_add_crop", {"bed": "bed-2", "crop": "lettuce"}, "c1")]},
    {"content": "", "reasoning_content": "",
     "tool_calls": [_call("load_tool_group", {"group": "watering"}, "c2")]},
    {"content": "", "reasoning_content": "",
     "tool_calls": [_call("watering_set_schedule", {"bed": "bed-2", "time": "07:00", "minutes": 10}, "c3")]},
    {"content": "Recorded the lettuce in bed-2 and set it to water daily at 07:00 for 10 minutes.", "reasoning_content": ""},
]


def _generate(scenario_key=SCENARIO_KEY):
    with fake_openai_server([USER, *NATIVE_REPLIES]) as (port, requests_seen, pending):
        generator = SynthChatGenerator(
            config_dir=ROOT / "SynthChat" / "config",
            scenarios_dir=SCENARIOS,
            rubrics_dir=ROOT / "SynthChat" / "rubrics",
            llm_client=LMStudioClient(host="127.0.0.1", port=port, model="local-test-model"),
            engine=None,
            environment_validator=EnvironmentValidator(backend="local"),
            enable_stage_validation=False,
        )
        result = generator.generate_single(
            scenario_key=scenario_key,
            scenario=ScenarioLoader(SCENARIOS).get_scenario(scenario_key),
            max_iterations=1,
            randomize_params=False,
        )
    return result, requests_seen, pending


def test_history_is_native_and_the_first_tool_list_includes_groups_it_loaded():
    result, requests_seen, pending = _generate()
    assert pending == []
    assert result.success is True and result.stage_failures == []
    first = requests_seen[1]["body"]
    roles = [message["role"] for message in first["messages"]]
    assert roles == ["system", "user", "assistant", "tool", "assistant", "tool", "assistant", "user"]
    history_load = first["messages"][2]
    assert history_load["content"] is None
    assert history_load["tool_calls"][0]["function"] == {"name": "load_tool_group", "arguments": '{"group": "planting"}'}
    assert first["messages"][3] == {"role": "tool", "tool_call_id": history_load["tool_calls"][0]["id"], "content": LOADED_PLANTING}
    assert first["messages"][5]["content"] == '["tomato", "basil"]'
    assert first["messages"][6] == {"role": "assistant", "content": "Bed-1 has tomato and basil."}
    assert first["messages"][7]["content"] == USER
    assert [tool["function"]["name"] for tool in first["tools"]] == [
        "garden_list_beds", "load_tool_group", "planting_list_crops", "planting_add_crop",
    ]
    summary = result.example["metadata"]["environment"]["tool_loading"]
    assert summary["start_loaded_groups"] == ["planting"]
    assert summary["counts"]["load"] == 1 and summary["counts"]["needless_load"] == 0
    assert summary["efficiency"]["score"] == 1.0
    kinds = [turn["kind"] for turn in result.example["conversation_trace"]]
    assert kinds.count("history_tool_result") == 2 and "history_tool_feedback" not in kinds


def test_a_group_loaded_before_the_shown_turns_is_listed_without_a_load_in_sight():
    result, requests_seen, pending = _generate("tool_loading_garden_midstream_loaded")
    assert pending == []
    assert result.success is True and result.stage_failures == []
    first = requests_seen[1]["body"]
    assert [message["role"] for message in first["messages"]] == ["system", "user", "assistant", "tool", "assistant", "user"]
    assert "load_tool_group" not in json.dumps(first["messages"])
    assert [tool["function"]["name"] for tool in first["tools"]] == [
        "garden_list_beds", "load_tool_group", "planting_list_crops", "planting_add_crop",
    ]
    summary = result.example["metadata"]["environment"]["tool_loading"]
    assert summary["start_loaded_groups"] == summary["start_groups_used"] == ["planting"]
    assert summary["efficiency"]["score"] == 1.0


def _row(result):
    return {
        "metadata": result.example["metadata"],
        "conversation_trace": result.example["conversation_trace"],
        "conversations": result.example["conversations"],
    }


def test_per_turn_rows_keep_native_history_as_context_and_train_only_live_steps():
    result, _, _ = _generate()
    rows = proj._build_sft_turn_rows(Path("run.jsonl"), 0, _row(result), reasoning=proj.ReasoningOptions(required="never"))
    assert [row["metadata"]["turn_index"] for row in rows] == [1, 2, 3, 4]
    first = rows[0]
    assert [m["role"] for m in first["conversations"]] == [
        "system", "user", "assistant", "tool", "assistant", "tool", "assistant", "user", "assistant",
    ]
    assert first["conversations"][3]["content"] == LOADED_PLANTING
    assert [tool["function"]["name"] for tool in json.loads(first["tools"])] == [
        "garden_list_beds", "load_tool_group", "planting_list_crops", "planting_add_crop",
    ]
    assert "watering_set_schedule" in rows[2]["tools"]

    tokenizer = _tokenizer()
    for row in rows:
        prepared = materialize_sft_example(
            tokenizer=tokenizer,
            record={"messages": row["conversations"], "tools": row["tools"]},
            max_seq_length=100_000,
            assistant_only_loss=True,
        )
        text = tokenizer.decode(prepared.input_ids)
        supervised = tokenizer.decode([t for t, label in zip(prepared.input_ids, prepared.labels) if label != -100])
        before_new_request = text[: text.index(USER)]
        # History assistant turns sit before the last user message: no think blocks, never trained.
        assert "<think>" not in before_new_request
        assert "<function=load_tool_group>" in before_new_request
        assert "load_tool_group>\n<parameter=group>\nplanting" not in supervised
        assert "Bed-1 has tomato and basil." not in supervised
        assert supervised.endswith("<|im_end|>")


def test_history_in_tool_list_format_must_replay_cleanly():
    environment = ScenarioLoader(SCENARIOS).get_scenario(SCENARIO_KEY)["environment"]
    broken = dict(environment, history=[{"user": "hi"}, {"tool_calls": [{"name": "planting_list_crops", "arguments": {"bed": "bed-1"}}]}])
    session = EnvironmentValidator(backend="local").start_session(system_prompt="", environment_config=broken)
    try:
        with pytest.raises(EnvironmentHistoryError, match="not loaded"):
            run_environment_episode(
                initial_messages=[{"role": "system", "content": "S"}, {"role": "user", "content": "U"}],
                session=session,
                respond=lambda messages, turn: AgenticModelResponse(message={"role": "assistant", "content": "x"}),
                validate=lambda message: {"passed": True, "tool_calls": []},
                history=parse_history(broken),
            )
    finally:
        session.close()


def test_structured_teacher_also_gets_the_native_history_in_its_context():
    def structured(name, args, call_id):
        return json.dumps({"content": None, "tool_calls": [_call(name, args, call_id)]})

    scenario = ScenarioLoader(SCENARIOS).get_scenario(SCENARIO_KEY)
    scenario = {**scenario, "assistant_generation": {"schema": "use_tools_response"},
                "prompts": {**scenario["prompts"], "assistant": "Continue the task."}}
    replies = [
        USER,
        structured("planting_add_crop", {"bed": "bed-2", "crop": "lettuce"}, "c1"),
        structured("load_tool_group", {"group": "watering"}, "c2"),
        structured("watering_set_schedule", {"bed": "bed-2", "time": "07:00", "minutes": 10}, "c3"),
        json.dumps({"content": "Done.", "tool_calls": None}),
    ]
    with fake_openai_server(replies) as (port, requests_seen, pending):
        generator = SynthChatGenerator(
            config_dir=ROOT / "SynthChat" / "config",
            scenarios_dir=SCENARIOS,
            rubrics_dir=ROOT / "SynthChat" / "rubrics",
            llm_client=LMStudioClient(host="127.0.0.1", port=port, model="local-test-model"),
            engine=None,
            environment_validator=EnvironmentValidator(backend="local"),
            enable_stage_validation=False,
        )
        result = generator.generate_single(
            scenario_key=SCENARIO_KEY, scenario=scenario, max_iterations=1, randomize_params=False,
        )
    assert pending == []
    assert result.success is True, result.stage_failures
    teacher_context = json.dumps(requests_seen[1]["body"]["messages"])
    assert "Bed-1 has tomato and basil." in teacher_context and "planting_list_crops" in teacher_context
    first_step = next(t for t in result.example["conversation_trace"] if t["kind"] == "assistant_response")
    assert "planting_add_crop" in [tool["function"]["name"] for tool in first_step["tools"]]
