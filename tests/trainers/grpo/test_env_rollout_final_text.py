"""env-GRPO with final-reply checks: no premature "task complete", reasoning stripped, no reply fails."""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "Trainers" / "grpo" / "src"))

from env_rollout import EpisodeSpec, _run_single_episode  # noqa: E402

from tests.environments.test_proof import CANNOT  # noqa: E402
from tests.trainers.grpo.test_env_rollout_tool_loading import (  # noqa: E402
    SCRIPT,
    ChatMLTokenizer,
    ScriptedVLLM,
    _assistant_text,
    _environment,
    _grpo_episode,
    _tool_message,
)

PROMPT = [{"role": "system", "content": "S"}, {"role": "user", "content": "When is bed-2 watered?"}]
LOOK = [
    _assistant_text(_tool_message("load_tool_group", {"group": "watering"}, "c1")),
    _assistant_text(_tool_message("watering_get_schedule", {"bed": "bed-2"}, "c2")),
]

# The same turns after a prompt that opened the thinking.
LOOK_THINKING = [f"I look it up.\n</think>\n\n{turn}" for turn in LOOK]


def _rollout(completions, max_turns=6, opens_thinking=False, stopped_turns=()):
    tokenizer = ChatMLTokenizer(opens_thinking)
    generator = ScriptedVLLM(tokenizer, [
        text + ("" if index in stopped_turns else "<|im_end|>") for index, text in enumerate(completions)
    ])
    trainer = types.SimpleNamespace(
        processing_class=tokenizer,
        use_vllm=True,
        vllm_mode="colocate",
        eos_token_id=tokenizer.eos_token_id,
        generation_config=types.SimpleNamespace(eos_token_id=[tokenizer.eos_token_id]),
    )
    spec = EpisodeSpec(prompt="p", prompt_messages=list(PROMPT), environment_config=json.loads(json.dumps(CANNOT)),
                       task_context={}, scenario="s")
    result = _run_single_episode(
        trainer=trainer,
        generate_rollout_completions=generator,
        spec=spec,
        env_training_cfg={"max_turns": max_turns, "continue_on_execution_error": True},
        faithful=True,
    )
    return result, generator, tokenizer


def test_cannot_world_reply_passes_without_a_task_complete_nudge():
    reply = "I checked bed-2 and maybe 07:15 was set before.\n</think>\n\nThere is no schedule set for bed-2 yet."
    result, generator, tokenizer = _rollout([*LOOK_THINKING, reply], opens_thinking=True)
    assert result.env_passed is True
    assert result.stop_reason == "text_response"
    assert all("task is complete" not in tokenizer.decode(prompt).lower() for prompt in generator.prompts)


def test_no_final_reply_fails_and_earns_no_pass():
    result, _, _ = _rollout(LOOK, max_turns=2)
    assert result.env_passed is False


# (the prompt opens thinking, the reply's thinking)
THINKING_ONLY = {
    "prompt-opened": (True, "I should tell them.\n</think>\n\n"),
    "think": (False, "<think>\nI should tell them.\n</think>\n\n"),
    "thinking": (False, "<thinking>I should tell them.</thinking>"),
    "two-blocks": (False, "<thinking>I should</thinking><thinking>tell them.</thinking>"),
}
CUT_OFF = {
    "prompt-opened": (True, "I should tell them that"),
    "think": (False, "<think>\nI should tell them that"),
}
ASKED = "There is no schedule set for bed-2 yet."


def _both_ways(opens_thinking, reply):
    """The reply after the environment passed and asked for one, and as the model's own."""
    before = "On it.\n</think>\n\n" if opens_thinking else ""
    work = [before + _assistant_text(message) + "<|im_end|>" for message in SCRIPT[:-1]]
    asked, _, _ = _grpo_episode(_environment(), [*work, reply], opens_thinking=opens_thinking)
    own, _, _ = _rollout([*(before + turn for turn in LOOK), reply], opens_thinking=opens_thinking)
    return asked, own


@pytest.mark.parametrize(
    ("opens_thinking", "reply"),
    [*THINKING_ONLY.values(), *CUT_OFF.values()],
    ids=[*THINKING_ONLY, *(f"cut-off-{name}" for name in CUT_OFF)],
)
def test_thinking_alone_is_no_final_reply(opens_thinking, reply):
    asked, own = _both_ways(opens_thinking, reply)
    assert (asked.stop_reason, asked.final_text_satisfied) == ("final_text_missing", False)
    assert (own.stop_reason, own.final_text_satisfied, own.env_passed) == ("text_response", False, False)


@pytest.mark.parametrize(("opens_thinking", "thinking"), THINKING_ONLY.values(), ids=THINKING_ONLY)
def test_a_reply_after_thinking_is_a_final_reply(opens_thinking, thinking):
    asked, own = _both_ways(opens_thinking, thinking + ASKED)
    assert (asked.stop_reason, asked.final_text_satisfied) == ("environment_passed_final_text", True)
    assert (own.stop_reason, own.final_text_satisfied, own.env_passed) == ("text_response", True, True)


@pytest.mark.parametrize("cut_off", [False, True])
@pytest.mark.parametrize("opens_thinking", [False, True])
def test_a_call_drafted_in_thinking_is_never_run(opens_thinking, cut_off):
    reply = ("" if opens_thinking else "<think>") + f"Maybe {LOOK[0]} first?"
    replies = [reply if cut_off else f"{reply}</think>{ASKED}"]
    result, _, _ = _rollout(replies, opens_thinking=opens_thinking, stopped_turns={0} if cut_off else ())
    assert (result.executed_tool_names, result.env_passed) == ([], False)


def test_the_rollout_hands_the_reward_each_turn_as_it_read_it():
    result, _, _ = _rollout([*LOOK_THINKING, "Done.\n</think>\n\n" + ASKED], opens_thinking=True)
    assert [turn["text"] for turn in result.parsed_turns] == ["", "", ASKED]
    assert [[call["name"] for call in turn["tool_calls"]] for turn in result.parsed_turns] == [
        ["load_tool_group"], ["watering_get_schedule"], [],
    ]
    # Chatter that ends in a stray tag is still chatter when the prompt opened no thinking.
    result, _, _ = _rollout([f"Sure, let me look.</think>{LOOK[0]}", LOOK[1], ASKED])
    assert result.parsed_turns[0]["text"] == "Sure, let me look.</think>"
    assert result.executed_tool_names == ["load_tool_group", "watering_get_schedule"]


def _native(name, argument, value):
    return f"<tool_call>\n<function={name}>\n<parameter={argument}>\n{value}\n</parameter>\n</function>\n</tool_call>"


def test_native_calls_run_and_an_unreadable_one_gets_an_answer_instead():
    load, look = _native("load_tool_group", "group", "watering"), _native("watering_get_schedule", "bed", "bed-2")
    unreadable = look.replace("</function>\n", "")
    result, generator, tokenizer = _rollout([load, unreadable, look, ASKED])
    assert [turn["unreadable"] for turn in result.parsed_turns] == [False, True, False, False]
    assert result.env_passed is True
    assert result.executed_tool_names == ["load_tool_group", "watering_get_schedule"]
    assert "No tool was run" in tokenizer.decode(generator.prompts[2])
    assert [len(turn["tool_calls"]) for turn in result.parsed_turns] == [1, 0, 1, 0]


def test_a_call_in_thinking_that_never_closes_gets_an_answer():
    result, generator, tokenizer = _rollout([f"<think>I look it up. {LOOK[0]}", *LOOK, ASKED])
    assert result.env_passed is True
    assert result.executed_tool_names == ["load_tool_group", "watering_get_schedule"]
    assert "never closed" in tokenizer.decode(generator.prompts[1])


def test_an_unreadable_call_is_no_final_reply():
    unreadable = ASKED + _native("nothing", "a", "b")
    work = [_assistant_text(message) for message in SCRIPT[:-1]]
    result, _, _ = _grpo_episode(_environment(), [*work, unreadable])
    assert (result.stop_reason, result.final_text_satisfied) == ("final_text_tool_calls_emitted", False)
    # Nor when the episode ends on it: its text isn't checked as an answer.
    result, _, _ = _rollout([*LOOK, unreadable], max_turns=3)
    assert (result.final_text_satisfied, result.env_passed) == (False, False)


def test_a_native_call_without_a_stop_token_is_not_run():
    look = _native("watering_get_schedule", "bed", "bed-2")
    assert _rollout([LOOK[0], look, ASKED])[0].executed_tool_names == ["load_tool_group", "watering_get_schedule"]
    stopped, generator, tokenizer = _rollout([LOOK[0], look, ASKED], stopped_turns={1})
    assert stopped.executed_tool_names == ["load_tool_group"]
    assert "cut off" in tokenizer.decode(generator.prompts[2])
