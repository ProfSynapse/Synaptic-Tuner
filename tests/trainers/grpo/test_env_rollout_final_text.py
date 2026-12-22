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


def _rollout(completions, max_turns=6):
    tokenizer = ChatMLTokenizer()
    generator = ScriptedVLLM(tokenizer, [text + "<|im_end|>" for text in completions])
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
    result, generator, tokenizer = _rollout([*LOOK, reply])
    assert result.env_passed is True
    assert result.stop_reason == "text_response"
    assert all("task is complete" not in tokenizer.decode(prompt).lower() for prompt in generator.prompts)


def test_no_final_reply_fails_and_earns_no_pass():
    result, _, _ = _rollout(LOOK, max_turns=2)
    assert result.env_passed is False


THINKING_ONLY = ["I should tell them.\n</think>\n\n", "<think>\nI should tell them.\n</think>\n\n", "<thinking>I should tell them.</thinking>"]


@pytest.mark.parametrize("reply", THINKING_ONLY)
def test_thinking_alone_is_no_final_reply(reply):
    # After the environment passed and a final reply was asked for.
    *work, answer = SCRIPT
    asked, _, _ = _grpo_episode(_environment(), [*map(_assistant_text, work), reply])
    assert (asked.stop_reason, asked.final_text_satisfied) == ("final_text_missing", False)
    # The model's own reply, in a world whose checks read it.
    own, _, _ = _rollout([*LOOK, reply])
    assert (own.stop_reason, own.final_text_satisfied, own.env_passed) == ("text_response", False, False)


@pytest.mark.parametrize("thinking", THINKING_ONLY)
def test_a_reply_after_thinking_is_a_final_reply(thinking):
    *work, answer = SCRIPT
    asked, _, _ = _grpo_episode(_environment(), [*map(_assistant_text, work), thinking + _assistant_text(answer)])
    assert (asked.stop_reason, asked.final_text_satisfied) == ("environment_passed_final_text", True)
    own, _, _ = _rollout([*LOOK, thinking + "There is no schedule set for bed-2 yet."])
    assert (own.stop_reason, own.final_text_satisfied, own.env_passed) == ("text_response", True, True)
