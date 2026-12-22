import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "Trainers" / "grpo" / "src"))

from env_rewards import build_env_reward_function


def test_build_env_reward_function_applies_stop_reason_penalties():
    reward = build_env_reward_function(
        {
            "success_reward": 1.0,
            "failure_penalty": -1.0,
            "step_penalty": 0.1,
            "max_tool_steps_penalty": 0.5,
            "text_before_completion_penalty": 0.25,
        }
    )

    scores = reward(
        ["a", "b"],
        env_passed=[True, False],
        stop_reason=["environment_passed_final_text", "max_tool_steps_exceeded"],
        total_turns=[2, 4],
    )

    assert scores[0] == 0.9
    assert scores[1] == -1.8


CALL = '<tool_call>{"name": "beds_list", "arguments": {}}</tool_call>'


@pytest.mark.parametrize(
    "before_call,score",
    [
        ("", 1.0),
        ("<think>\nI need the beds first.\n</think>\n\n", 1.0),
        ("I need the beds first.\n</think>\n\n", 1.0),  # the generation prompt opened the block
        ("<think>\n\n</think>\n\n", 1.0),
        ("<thinking>I need the beds first.</thinking>", 1.0),
        # Real chatter still costs, with or without thinking.
        ("Sure, let me look.\n", 0.65),
        ("<think>I need the beds first.</think>\nSure, let me look.\n", 0.65),
        ("Sure, let me look.\n<think>I need the beds first.</think>\n", 0.65),
        ("I need the beds first.\n</think>\nSure, let me look.\n", 0.65),
    ],
)
def test_thinking_before_a_tool_call_is_not_mixed_text(before_call, score):
    reward = build_env_reward_function({"success_reward": 1.0, "tool_text_mix_penalty": 0.35})
    assert reward([before_call + CALL], env_passed=[True]) == [pytest.approx(score)]


def test_thinking_in_a_multi_turn_episode_costs_nothing_and_hides_no_call():
    reward = build_env_reward_function({"tool_text_mix_penalty": 0.35, "tool_call_parse_reward": 0.1, "no_tool_call_penalty": 0.5})
    episode = f"First the beds.\n</think>\n\n{CALL}\ntool result\nNow I know.\n</think>\n\nBed-2 is free."
    turns = [
        {"text": "", "tool_calls": [{"name": "beds_list", "arguments": {}}]},
        {"text": "Bed-2 is free.", "tool_calls": []},
    ]
    scores = reward([episode], parsed_turns=[turns], env_passed=[True], expected_tool_names=[["beds_list"]])
    assert scores == [pytest.approx(1.1)]


def test_thinking_without_a_call_still_counts_as_no_call():
    reward = build_env_reward_function({"tool_text_mix_penalty": 0.35, "no_tool_call_penalty": 0.5})
    scores = reward(
        ["<think>I need the beds first.</think>", "I need the beds first.\n</think>\n\n"],
        env_passed=[True, True], expected_tool_names=[["beds_list"]] * 2,
    )
    assert scores == [0.5, 0.5]


def test_the_reward_uses_the_turns_as_the_rollout_read_them():
    reward = build_env_reward_function({"tool_text_mix_penalty": 0.35, "tool_call_parse_reward": 0.1, "no_tool_call_penalty": 0.5})
    look = {"name": "beds_list", "arguments": {}}
    turns = [
        [{"text": "Which bed?", "tool_calls": []}],
        [{"text": "Sure, let me look.</think>", "tool_calls": [look]}],
        [{"text": "", "tool_calls": [look]}, {"text": "Bed-2 is free.", "tool_calls": []}],
    ]
    scores = reward([CALL] * 3, parsed_turns=turns, env_passed=[True] * 3, expected_tool_names=[["beds_list"]] * 3)
    assert scores == [pytest.approx(0.5), pytest.approx(0.75), pytest.approx(1.1)]


def test_unreadable_calls_are_never_cheaper_than_wrong_arguments_with_the_shipped_rewards():
    config = yaml.safe_load((ROOT / "Trainers/grpo/configs/env_config.yaml").read_text(encoding="utf-8"))["rewards"]
    reward = build_env_reward_function(config)

    def score(turns, statuses, passed):
        return reward(
            [""], parsed_turns=[turns], env_passed=[passed], final_text_satisfied=[passed], total_turns=[len(turns)],
            executed_tool_statuses=[statuses], environment_issue_levels=[["error"] * statuses.count("error")],
        )[0]

    good = {"text": "", "tool_calls": [{"name": "beds_list", "arguments": {}}], "unreadable": False}
    broken = {"text": "", "tool_calls": [], "unreadable": True}
    for passed in (True, False):
        wrong_arguments = score([good, good], ["error", "ok"], passed)
        unreadable = reward(
            [""], parsed_turns=[[broken, good]], env_passed=[passed], final_text_satisfied=[passed], total_turns=[2],
            executed_tool_statuses=[["ok"]], environment_issue_levels=[["error"]],
        )[0]
        assert unreadable < wrong_arguments
