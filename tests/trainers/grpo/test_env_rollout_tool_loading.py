"""env-GRPO rollouts across a tool-group load, and parity with SFT rows.

A real environment session (local backend) runs the tool-loading config; a
scripted generator stands in for vLLM. Checks:

* each turn's prompt extends the previous prompt plus the sampled ids;
* newly loaded schemas arrive in the appended context ids (mask 0), never by
  changing earlier ids;
* only sampled ids carry mask 1;
* the per-turn SFT rows projected (``--sft-transcript rollout``) from the same
  episode generated through SynthChat's loop render to exactly the GRPO prompt
  ids for that turn, and their supervised labels are exactly the sampled ids.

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

from env_rewards import build_env_reward_function  # noqa: E402
from env_rollout import EpisodeSpec, _run_single_episode, build_rollout_func  # noqa: E402

from SynthChat.scripts import project_rollout_datasets as proj  # noqa: E402
from shared.agentic_loop import AgenticModelResponse, run_environment_episode  # noqa: E402
from shared.environments import EnvironmentValidator  # noqa: E402
from shared.sft_preprocessing import materialize_sft_example, sanitize_messages_for_chat_template  # noqa: E402


class ChatMLTokenizer:
    """Character-level tokenizer with a prefix-stable ChatML template."""

    SPECIAL = {"<|im_start|>": 1, "<|im_end|>": 2, "<|endoftext|>": 3}
    OFFSET = 100

    def __init__(self, opens_thinking: bool = False):
        # Like templates that start every reply inside the model's thinking.
        self.reply_prefix = "<think>\n" if opens_thinking else ""
        self.inverse = {v: k for k, v in self.SPECIAL.items()}
        self.eos_token_id = self.SPECIAL["<|im_end|>"]
        self.all_special_ids = list(self.SPECIAL.values())

    def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
        ids: List[int] = []
        pos = 0
        while pos < len(text):
            for token, token_id in self.SPECIAL.items():
                if text.startswith(token, pos):
                    ids.append(token_id)
                    pos += len(token)
                    break
            else:
                ids.append(ord(text[pos]) + self.OFFSET)
                pos += 1
        return ids

    def decode(self, ids, skip_special_tokens: bool = False) -> str:
        out = []
        for token_id in ids:
            if token_id in self.inverse:
                if not skip_special_tokens:
                    out.append(self.inverse[token_id])
            else:
                out.append(chr(token_id - self.OFFSET))
        return "".join(out)

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False, **_kwargs):
        assert tokenize is False
        text = "".join(f"<|im_start|>{m['role']}\n{m.get('content') or ''}<|im_end|>\n" for m in messages)
        if add_generation_prompt:
            text += "<|im_start|>assistant\n" + self.reply_prefix
        return text


class ScriptedVLLM:
    def __init__(self, tokenizer, completions: List[str]):
        self.tokenizer = tokenizer
        self.completions = list(completions)
        self.prompts: List[List[int]] = []
        self.sampled: List[List[int]] = []

    def __call__(self, trainer, prompts, *, as_chat=None):
        prompt_ids = list(prompts[0]["prompt_token_ids"])
        completion_ids = self.tokenizer.encode(self.completions[len(self.sampled)])
        self.prompts.append(prompt_ids)
        self.sampled.append(completion_ids)
        return [{"prompt_ids": prompt_ids, "completion_ids": completion_ids, "logprobs": [-0.5] * len(completion_ids)}]


SCHEDULE_SCHEMA = {
    "type": "object",
    "properties": {"bed": {"type": "string"}, "time": {"type": "string"}},
    "required": ["bed", "time"],
    "additionalProperties": False,
}
FINAL_TEXT_PROMPT = "The change is complete. Reply briefly without tools."
SYSTEM = "You help a gardener.\n\nCATALOGUE"
USER = "Water bed-2 at 07:00 please."


def _environment(**presentation) -> Dict[str, Any]:
    tool_loading: Dict[str, Any] = {
        "loader": {"name": "load_tool_group"},
        "starting_tools": ["beds_list"],
        "groups": {
            "watering": {"description": "Change watering schedules.", "tools": ["watering_set"]},
            "planting": {"description": "Record crops.", "tools": ["planting_add"]},
        },
        "tools": {
            "beds_list": {"description": "List beds.", "parameters": {"type": "object", "properties": {}}},
            "watering_set": {"description": "Set a schedule.", "parameters": SCHEDULE_SCHEMA, "simulated_output": "saved"},
            "planting_add": {"description": "Add a crop.", "parameters": {"type": "object", "properties": {}}},
        },
        "expected_groups": ["watering"],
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
INITIAL = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": USER}]


def _assistant_text(message: Dict[str, Any]) -> str:
    """The text a model trained on the SFT rows emits for this message."""
    return sanitize_messages_for_chat_template([message])[0]["content"]


def _synthchat_episode(environment):
    """Generate the episode the way SynthChat's agentic loop does."""
    session = EnvironmentValidator(backend="local").start_session(system_prompt=SYSTEM, environment_config=environment)
    loop = environment["loop"]
    try:
        return run_environment_episode(
            initial_messages=INITIAL,
            session=session,
            respond=lambda _messages, turn: AgenticModelResponse(message=SCRIPT[turn - 1]),
            validate=lambda message: {"passed": True, "tool_calls": message.get("tool_calls") or []},
            max_turns=loop["max_turns"],
            stop_on_environment_pass=loop["stop_on_environment_pass"],
            continue_on_execution_error=True,
            require_final_text_after_pass=loop["require_final_text_after_pass"],
            final_text_prompt=loop["final_text_prompt"],
            tool_result_format=loop["tool_result_format"],
        )
    finally:
        session.close()


def _grpo_episode(environment, completions, opens_thinking=False):
    tokenizer = ChatMLTokenizer(opens_thinking)
    generator = ScriptedVLLM(tokenizer, completions)
    trainer = types.SimpleNamespace(
        processing_class=tokenizer,
        use_vllm=True,
        vllm_mode="colocate",
        eos_token_id=tokenizer.eos_token_id,
        generation_config=types.SimpleNamespace(eos_token_id=[tokenizer.eos_token_id]),
    )
    spec = EpisodeSpec(
        prompt="p",
        prompt_messages=[dict(message) for message in INITIAL],
        environment_config=environment,
        task_context={},
        scenario="tool-loading",
    )
    result = _run_single_episode(
        trainer=trainer,
        generate_rollout_completions=generator,
        spec=spec,
        env_training_cfg={"max_turns": 6},
        faithful=True,
    )
    return result, generator, tokenizer


@pytest.mark.parametrize("presentation", [{}, {"delivery": "message"}])
def test_grpo_rollout_across_a_load_extends_prompts_and_masks_only_sampled_ids(presentation):
    environment = _environment(**presentation)
    completions = [_assistant_text(message) + "<|im_end|>" for message in SCRIPT]
    result, generator, tokenizer = _grpo_episode(environment, completions)

    assert result.stop_reason == "environment_passed_final_text"
    assert result.env_passed is True
    assert result.prefix_mismatch_count == 0
    assert result.tool_loading_counts["load"] == 1
    assert sum(result.tool_loading_counts.values()) == 1

    p1, p2, p3 = generator.prompts
    c1, c2, c3 = generator.sampled
    assert p2[: len(p1) + len(c1)] == p1 + c1
    assert p3[: len(p2) + len(c2)] == p2 + c2
    s1 = p2[len(p1) + len(c1):]
    s2 = p3[len(p2) + len(c2):]
    loaded_context = tokenizer.decode(s1)
    # The schemas of the loaded group arrive only in the appended context.
    assert "watering_set" not in tokenizer.decode(p1 + c1)
    assert "watering_set" in loaded_context and "Loaded tool group" in loaded_context
    if presentation.get("delivery") == "message":
        assert loaded_context.count("<|im_start|>user\n") == 2
        assert '<|im_start|>user\nTools loaded from group "watering"' in loaded_context
    assert FINAL_TEXT_PROMPT in tokenizer.decode(s2)

    assert result.prompt_ids == p1
    assert result.completion_ids == c1 + s1 + c2 + s2 + c3
    assert result.env_mask == [1] * len(c1) + [0] * len(s1) + [1] * len(c2) + [0] * len(s2) + [1] * len(c3)
    trained = [token for token, mask in zip(result.completion_ids, result.env_mask) if mask]
    assert trained == c1 + c2 + c3


@pytest.mark.parametrize("presentation", [{}, {"delivery": "message"}])
def test_per_turn_sft_rows_show_exactly_the_grpo_prompt_and_train_only_the_reply(presentation):
    environment = _environment(**presentation)
    episode = _synthchat_episode(environment)
    assert episode.environment_result.passed is True

    row = {
        "metadata": {"scenario": "tool-loading", "environment": episode.environment_result.to_dict()},
        "conversation_trace": episode.conversation_trace,
    }
    sft_rows = proj._build_sft_turn_rows(Path("run.jsonl"), 0, row, transcript=proj.SFT_TRANSCRIPT_ROLLOUT)
    assert len(sft_rows) == 3
    assert all(item["metadata"]["transcript"] == "rollout" for item in sft_rows)

    completions = [_assistant_text(item["conversations"][-1]) + "<|im_end|>" for item in sft_rows]
    result, generator, tokenizer = _grpo_episode(environment, completions)
    assert result.prefix_mismatch_count == 0

    for turn, item in enumerate(sft_rows):
        prepared = materialize_sft_example(
            tokenizer=tokenizer,
            record={"messages": item["conversations"]},
            max_seq_length=100_000,
            assistant_only_loss=True,
        )
        grpo_prompt = generator.prompts[turn]
        sampled = generator.sampled[turn]
        assert prepared.input_ids[: len(grpo_prompt)] == grpo_prompt, f"turn {turn + 1} prompt differs"
        supervised = [token for token, label in zip(prepared.input_ids, prepared.labels) if label != -100]
        assert supervised == sampled, f"turn {turn + 1} supervised ids differ from the sampled reply"


def test_default_sft_transcript_is_unchanged_and_differs_from_the_rollout():
    episode = _synthchat_episode(_environment())
    trace = episode.conversation_trace
    legacy, _, _, _ = proj._trace_conversation(trace)
    rollout, _, _, _ = proj._trace_conversation(trace, proj.SFT_TRANSCRIPT_ROLLOUT)
    assert [message["role"] for message in legacy] == ["system", "user", "assistant", "tool", "assistant", "tool", "assistant"]
    assert [message["role"] for message in rollout] == [
        "system", "user", "assistant", "user", "assistant", "user", "user", "assistant",
    ]
    assert rollout[6]["content"] == FINAL_TEXT_PROMPT


def test_rollout_transcript_drops_rejected_turns_and_teacher_feedback():
    trace = [
        {"role": "system", "kind": "prompt_message", "content": "S"},
        {"role": "user", "kind": "prompt_message", "content": "U"},
        {"role": "assistant", "kind": "assistant_response", "turn_index": 1, "raw": {"content": "bad json"}},
        {"role": "user", "kind": "validation_feedback", "turn_index": 1, "content": "fix it"},
        {"role": "assistant", "kind": "assistant_response", "turn_index": 2, "raw": {"content": "good"}},
        {"role": "user", "kind": "judge_feedback", "turn_index": 2, "content": "tutor note"},
    ]
    conversations, positions, has_user, has_assistant = proj._trace_conversation(trace, proj.SFT_TRANSCRIPT_ROLLOUT)
    assert conversations == [
        {"role": "system", "content": "S"},
        {"role": "user", "content": "U"},
        {"role": "assistant", "content": "good"},
    ]
    assert positions == {2: 2}
    assert has_user and has_assistant
    with pytest.raises(ValueError, match="Unknown SFT transcript mode"):
        proj._trace_conversation(trace, "other")


def test_rollout_func_exposes_counts_and_rewards_use_them(monkeypatch):
    environment = _environment()
    tokenizer = ChatMLTokenizer()
    before_load = _tool_message("watering_set", {"bed": "bed-2", "time": "07:00"}, "c0")
    script = [before_load, *SCRIPT]
    completions = [_assistant_text(message) + "<|im_end|>" for message in script]
    generator = ScriptedVLLM(tokenizer, completions)
    registry = {
        "p": EpisodeSpec(prompt="p", prompt_messages=list(INITIAL), environment_config=environment, task_context={}, scenario="s"),
    }
    import env_rollout

    monkeypatch.setattr(env_rollout, "_import_openenv_helpers", lambda: types.SimpleNamespace(generate_rollout_completions=generator))
    rollout = build_rollout_func(
        registry=registry,
        env_training_cfg={"max_turns": 6},
        use_vllm=True,
        runtime_support={"has_env_mask": True},
    )
    trainer = types.SimpleNamespace(
        processing_class=tokenizer,
        use_vllm=True,
        vllm_mode="colocate",
        eos_token_id=tokenizer.eos_token_id,
        generation_config=types.SimpleNamespace(eos_token_id=[tokenizer.eos_token_id]),
    )
    output = rollout(["p"], trainer)
    counts = output["tool_loading_counts"][0]
    assert counts["call_before_load"] == 1 and counts["load"] == 1
    assert output["env_passed"] == [True]

    reward = build_env_reward_function({"success_reward": 1.0, "tool_loading_penalties": {"call_before_load": 0.25}})
    no_penalty = build_env_reward_function({"success_reward": 1.0})
    kwargs = {key: value for key, value in output.items() if key not in {"prompt_ids", "completion_ids", "logprobs"}}
    assert reward(["done"], **kwargs) == [pytest.approx(0.75)]
    assert no_penalty(["done"], **kwargs) == [pytest.approx(1.0)]


def test_rollout_output_has_no_tool_loading_column_without_the_config(monkeypatch):
    environment = _environment()
    environment.pop("tool_loading")
    environment["assertions"] = []
    tokenizer = ChatMLTokenizer()
    generator = ScriptedVLLM(tokenizer, ["All done.<|im_end|>"])
    import env_rollout

    monkeypatch.setattr(env_rollout, "_import_openenv_helpers", lambda: types.SimpleNamespace(generate_rollout_completions=generator))
    rollout = build_rollout_func(
        registry={"p": EpisodeSpec(prompt="p", prompt_messages=list(INITIAL), environment_config=environment, task_context={}, scenario="s")},
        env_training_cfg={"max_turns": 2, "stop_on_environment_pass": False, "require_final_text_after_pass": False},
        use_vllm=True,
        runtime_support={"has_env_mask": True},
    )
    trainer = types.SimpleNamespace(
        processing_class=tokenizer,
        use_vllm=True,
        vllm_mode="colocate",
        eos_token_id=tokenizer.eos_token_id,
        generation_config=types.SimpleNamespace(eos_token_id=[tokenizer.eos_token_id]),
    )
    output = rollout(["p"], trainer)
    assert "tool_loading_counts" not in output
