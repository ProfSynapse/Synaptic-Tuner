"""Mid-conversation episodes end to end: generation, SFT rows and env-GRPO.

The episode starts after a scripted earlier exchange that loaded the
``planting`` group. Checks:

* SynthChat's loop replays the history through the environment and places it
  between the system prompt and the new request, traced as ``history_*``;
* the env-GRPO prompt built from that row holds the same history, the rollout
  replays it, and the first live turn can call a tool loaded earlier;
* per-turn SFT rows (``--sft-transcript rollout``) render to exactly the GRPO
  prompt ids for each live turn and supervise only that turn's sampled ids:
  earlier (history) assistant turns are never targets;
* projections that cannot keep history out of their targets drop the episode
  and count it.

No TRL, torch, model or network is needed.
"""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path
from typing import Any, Dict, List

import pytest

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "Trainers" / "grpo" / "src"))

from env_dataset import _extract_initial_messages_with_history, _has_history  # noqa: E402
from env_rewards import build_env_reward_function  # noqa: E402
from env_rollout import EpisodeSpec, _run_single_episode  # noqa: E402

from SynthChat.scripts import project_rollout_datasets as proj  # noqa: E402
from shared.agentic_loop import AgenticModelResponse, run_environment_episode  # noqa: E402
from shared.environments import EnvironmentValidator  # noqa: E402
from shared.environments.history import EnvironmentHistoryError, parse_history  # noqa: E402
from shared.sft_preprocessing import materialize_sft_example, sanitize_messages_for_chat_template  # noqa: E402
from tests.trainers.grpo.test_env_rollout_tool_loading import ChatMLTokenizer, ScriptedVLLM  # noqa: E402

SCHEDULE_SCHEMA = {
    "type": "object",
    "properties": {"bed": {"type": "string"}, "time": {"type": "string"}},
    "required": ["bed", "time"],
    "additionalProperties": False,
}
FINAL_TEXT_PROMPT = "The change is complete. Reply briefly without tools."
SYSTEM = "You help a gardener.\n\nCATALOGUE"
USER = "Thanks. Now water bed-2 at 07:00 please."
INITIAL = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": USER}]
HISTORY = [
    {"user": "Which crops are in bed-1?"},
    {"tool_calls": [{"name": "load_tool_group", "arguments": {"group": "planting"}}]},
    {"tool_calls": [{"name": "planting_list", "arguments": {"bed": "bed-1"}}]},
    {"assistant": "Bed-1 has tomato and basil."},
]


def _environment(**presentation) -> Dict[str, Any]:
    tool_loading: Dict[str, Any] = {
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
        "best_path": {"tool_calls": 2},
    }
    if presentation:
        tool_loading["presentation"] = presentation
    return {
        "loop": {
            "enabled": True,
            "mode": "agentic",
            "max_turns": 6,
            "stop_on_environment_pass": True,
            "require_final_text_after_pass": True,
            "final_text_prompt": FINAL_TEXT_PROMPT,
            "tool_result_format": "json",
        },
        "tool_loading": tool_loading,
        "history": HISTORY,
        "assertions": [
            {"type": "group_loaded", "group": "watering"},
            {"type": "tool_called", "tool": "watering_set", "arguments": {"bed": "bed-2", "time": "07:00"}},
        ],
    }


def _tool_message(name, args, call_id):
    return {
        "role": "assistant",
        "content": None,
        "tool_calls": [{"id": call_id, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}],
    }


SCRIPT = [
    _tool_message("load_tool_group", {"group": "watering"}, "c1"),
    _tool_message("watering_set", {"bed": "bed-2", "time": "07:00"}, "c2"),
    {"role": "assistant", "content": "Done: bed-2 is watered at 07:00.", "tool_calls": None},
]


def _assistant_text(message: Dict[str, Any]) -> str:
    return sanitize_messages_for_chat_template([message])[0]["content"]


def _synthchat_episode(environment, script=SCRIPT):
    session = EnvironmentValidator(backend="local").start_session(system_prompt=SYSTEM, environment_config=environment)
    loop = environment["loop"]
    seen: List[List[Dict[str, Any]]] = []

    def respond(messages, turn):
        seen.append([dict(message) for message in messages])
        return AgenticModelResponse(message=script[turn - 1])

    try:
        episode = run_environment_episode(
            initial_messages=INITIAL,
            session=session,
            respond=respond,
            validate=lambda message: {"passed": True, "tool_calls": message.get("tool_calls") or []},
            max_turns=loop["max_turns"],
            stop_on_environment_pass=loop["stop_on_environment_pass"],
            continue_on_execution_error=True,
            require_final_text_after_pass=loop["require_final_text_after_pass"],
            final_text_prompt=loop["final_text_prompt"],
            tool_result_format=loop["tool_result_format"],
            history=parse_history(environment),
        )
    finally:
        session.close()
    return episode, seen


def _row(episode):
    return {
        "metadata": {"scenario": "tool-loading-history", "environment": episode.environment_result.to_dict()},
        "conversations": episode.messages,
        "conversation_trace": episode.conversation_trace,
    }


def _trainer(tokenizer):
    return types.SimpleNamespace(
        processing_class=tokenizer,
        use_vllm=True,
        vllm_mode="colocate",
        eos_token_id=tokenizer.eos_token_id,
        generation_config=types.SimpleNamespace(eos_token_id=[tokenizer.eos_token_id]),
    )


def _grpo_episode(environment, prompt_messages, completions):
    tokenizer = ChatMLTokenizer()
    generator = ScriptedVLLM(tokenizer, completions)
    spec = EpisodeSpec(
        prompt="p",
        prompt_messages=[dict(message) for message in prompt_messages],
        environment_config=environment,
        task_context={},
        scenario="tool-loading-history",
    )
    result = _run_single_episode(
        trainer=_trainer(tokenizer),
        generate_rollout_completions=generator,
        spec=spec,
        env_training_cfg={"max_turns": 6},
        faithful=True,
    )
    return result, generator, tokenizer


def test_generation_replays_history_between_system_prompt_and_new_request():
    episode, seen = _synthchat_episode(_environment())
    assert episode.environment_result.passed is True
    assert episode.stop_reason == "environment_passed_final_text"

    roles = [message["role"] for message in seen[0]]
    assert roles == ["system", "user", "assistant", "user", "assistant", "user", "assistant", "user"]
    assert seen[0][1]["content"] == "Which crops are in bed-1?"
    assert "Loaded tool group" in seen[0][3]["content"]
    assert "tomato" in seen[0][5]["content"]
    assert seen[0][6]["content"] == "Bed-1 has tomato and basil."
    assert seen[0][7]["content"] == USER

    kinds = [turn["kind"] for turn in episode.conversation_trace[:8]]
    assert kinds == [
        "prompt_message",
        "history_user",
        "history_assistant",
        "history_tool_feedback",
        "history_assistant",
        "history_tool_feedback",
        "history_assistant",
        "prompt_message",
    ]
    live = [turn for turn in episode.conversation_trace if turn["kind"] == "assistant_response"]
    assert [turn["turn_index"] for turn in live] == [1, 2, 3]

    summary = episode.environment_result.tool_loading
    assert summary["start_loaded_groups"] == ["planting"]
    assert summary["counts"]["load"] == 1
    assert summary["efficiency"]["score"] == 1.0
    assert episode.environment_result.episode_trace.total_tool_calls == 2


@pytest.mark.parametrize("presentation", [{}, {"delivery": "message"}])
def test_grpo_prompt_holds_the_history_and_sft_rows_match_it_turn_by_turn(presentation):
    environment = _environment(**presentation)
    episode, _ = _synthchat_episode(environment)
    row = _row(episode)
    assert _has_history(row["conversation_trace"])

    prompt_messages = _extract_initial_messages_with_history(row["conversation_trace"])
    # With message delivery the loaded schemas follow the load's tool results
    # as one more user message.
    load_follow = ["user", "user"] if presentation else ["user"]
    assert [message["role"] for message in prompt_messages] == [
        "system", "user", "assistant", *load_follow, "assistant", "user", "assistant", "user",
    ]
    assert prompt_messages[-1]["content"] == USER
    # Earlier tool calls are text, written the way a trained model writes them.
    assert prompt_messages[2]["content"].startswith("tool_call: load_tool_group")
    assert all("tool_calls" not in message for message in prompt_messages)

    sft_rows = proj._build_sft_turn_rows(Path("run.jsonl"), 0, row, transcript=proj.SFT_TRANSCRIPT_ROLLOUT)
    assert [item["metadata"]["turn_index"] for item in sft_rows] == [1, 2, 3]

    completions = [_assistant_text(item["conversations"][-1]) + "<|im_end|>" for item in sft_rows]
    result, generator, tokenizer = _grpo_episode(environment, prompt_messages, completions)
    assert result.env_passed is True
    assert result.prefix_mismatch_count == 0
    assert result.tool_loading_counts["load"] == 1
    assert result.tool_loading_counts["excess_tool_calls"] == 0
    assert "Bed-1 has tomato and basil." in tokenizer.decode(generator.prompts[0])

    for turn, item in enumerate(sft_rows):
        prepared = materialize_sft_example(
            tokenizer=tokenizer,
            record={"messages": item["conversations"]},
            max_seq_length=100_000,
            assistant_only_loss=True,
        )
        assert prepared.input_ids[: len(generator.prompts[turn])] == generator.prompts[turn], f"turn {turn + 1}"
        supervised = [token for token, label in zip(prepared.input_ids, prepared.labels) if label != -100]
        assert supervised == generator.sampled[turn], f"turn {turn + 1} supervised ids differ"


def test_first_live_turn_can_call_a_tool_loaded_in_the_history():
    environment = _environment()
    environment["assertions"] = [{"type": "tool_called", "tool": "planting_list", "arguments": {"bed": "bed-2"}}]
    episode, _ = _synthchat_episode(environment)
    prompt_messages = _extract_initial_messages_with_history(_row(episode)["conversation_trace"])
    completions = [
        _assistant_text(_tool_message("planting_list", {"bed": "bed-2"}, "c1")) + "<|im_end|>",
        "Bed-2 has tomato and basil.<|im_end|>",
    ]
    result, _, _ = _grpo_episode(environment, prompt_messages, completions)
    assert result.env_passed is True
    assert result.tool_loading_counts["call_before_load"] == 0
    assert result.tool_loading_counts["missing_load"] == 1  # watering was never needed after all
    assert result.executed_tool_names == ["planting_list"]


def test_grpo_rollout_starts_with_a_group_no_shown_turn_loaded():
    environment = _environment()
    environment["tool_loading"]["loaded_groups"] = ["planting"]
    environment["history"] = [HISTORY[0], *HISTORY[2:]]
    environment["assertions"] = [{"type": "tool_called", "tool": "planting_list", "arguments": {"bed": "bed-2"}}]
    episode, _ = _synthchat_episode(environment)
    prompt_messages = _extract_initial_messages_with_history(_row(episode)["conversation_trace"])
    assert "load_tool_group" not in json.dumps(prompt_messages)
    completions = [
        _assistant_text(_tool_message("planting_list", {"bed": "bed-2"}, "c1")) + "<|im_end|>",
        "Bed-2 has tomato and basil.<|im_end|>",
    ]
    result, _, _ = _grpo_episode(environment, prompt_messages, completions)
    assert result.env_passed is True
    assert result.executed_tool_names == ["planting_list"]
    assert result.tool_loading_counts["call_before_load"] == 0


def test_rollout_refuses_a_prompt_whose_history_disagrees_with_the_environment():
    environment = _environment()
    episode, _ = _synthchat_episode(environment)
    prompt_messages = _extract_initial_messages_with_history(_row(episode)["conversation_trace"])
    prompt_messages[5]["content"] = prompt_messages[5]["content"].replace("tomato", "carrot")
    with pytest.raises(EnvironmentHistoryError, match="does not match the environment"):
        _grpo_episode(environment, prompt_messages, ["unused<|im_end|>"])


def test_history_is_context_in_both_transcripts_and_never_a_target():
    episode, _ = _synthchat_episode(_environment())
    trace = episode.conversation_trace
    tool_role, positions, _, _ = proj._trace_conversation(trace)
    assert [message["role"] for message in tool_role[:8]] == [
        "system", "user", "assistant", "tool", "assistant", "tool", "assistant", "user",
    ]
    assert tool_role[2]["tool_calls"][0]["function"]["name"] == "load_tool_group"
    assert sorted(positions) == [1, 2, 3]
    assert min(positions.values()) == 8

    rollout, rollout_positions, _, _ = proj._trace_conversation(trace, proj.SFT_TRANSCRIPT_ROLLOUT)
    assert [message["role"] for message in rollout[:8]] == [
        "system", "user", "assistant", "user", "assistant", "user", "assistant", "user",
    ]
    assert min(rollout_positions.values()) == 8


def test_projections_that_would_train_history_drop_the_episode_and_count_it():
    episode, _ = _synthchat_episode(_environment())
    row = _row(episode)
    row["metadata"]["labels"] = {"filter": {"kto_candidate_label": True}}
    history_stats = {"sft_dropped_episodes": 0, "kto_dropped_episodes": 0, "grpo_dropped_episodes": 0}
    assert proj._build_sft_row(Path("run.jsonl"), 0, row, history_stats=history_stats) is None
    assert proj._build_kto_row(Path("run.jsonl"), 0, row, history_stats=history_stats) is None
    assert proj._build_grpo_row(Path("run.jsonl"), 0, row, history_stats=history_stats) is None
    assert history_stats == {"sft_dropped_episodes": 1, "kto_dropped_episodes": 1, "grpo_dropped_episodes": 1}

    tool_turns = proj._build_grpo_tool_turn_rows(Path("run.jsonl"), 0, row, "full")
    assert len(tool_turns) == 2
    assert tool_turns[0]["prompt"][0]["content"] == "Which crops are in bed-1?"
    assert tool_turns[0]["ground_truth_tool"] == "load_tool_group"


def test_reward_penalties_use_best_path_counts_and_respect_the_cap():
    counts = {"call_before_load": 2, "needless_load": 1, "excess_tool_calls": 3, "missing_load": 0}
    kwargs = {"env_passed": [True], "tool_loading_counts": [counts]}
    penalties = {"call_before_load": 0.1, "needless_load": 0.1, "excess_tool_calls": 0.05}
    uncapped = build_env_reward_function({"success_reward": 1.0, "tool_loading_penalties": penalties})
    capped = build_env_reward_function(
        {"success_reward": 1.0, "tool_loading_penalties": penalties, "tool_loading_penalty_cap": 0.2}
    )
    assert uncapped(["done"], **kwargs) == [pytest.approx(1.0 - 0.45)]
    assert capped(["done"], **kwargs) == [pytest.approx(0.8)]
    with pytest.raises(ValueError, match="tool_loading_penalty_cap"):
        build_env_reward_function({"tool_loading_penalty_cap": -1})
