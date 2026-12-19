"""``delivery: tool_list`` end to end: generation, per-turn SFT rows, training render.

SynthChat generates a load / use / answer episode through the LM Studio
provider against a fake local server. The per-turn projection must give each
row the tool list in force at that turn, and the SFT materializer must pass it
to a real Hugging Face chat template (a Qwen3.5-style fixture) and train only
the last assistant turn. No model, tokenizer download or network is used.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tests" / "synthchat"))

from test_tool_loading_generation import fake_openai_server  # noqa: E402

from SynthChat.generator import ScenarioLoader, SynthChatGenerator  # noqa: E402
from SynthChat.scripts import project_rollout_datasets as proj  # noqa: E402
from shared.environments import EnvironmentValidator  # noqa: E402
from shared.llm.providers.lmstudio import LMStudioClient  # noqa: E402
from shared.sft_preprocessing import materialize_sft_example  # noqa: E402

TEMPLATE = (ROOT / "tests" / "fixtures" / "chat_templates" / "qwen35_style_tools.jinja").read_text(encoding="utf-8")
SCENARIOS = ROOT / "SynthChat" / "scenarios"
SCENARIO_KEY = "tool_loading_garden_watering_tool_list"


def _tokenizer():
    """A real PreTrainedTokenizerFast (byte-level, no merges) carrying the fixture template."""
    from tokenizers import Tokenizer, decoders, models
    from tokenizers.pre_tokenizers import ByteLevel
    from transformers import PreTrainedTokenizerFast

    alphabet = sorted(ByteLevel.alphabet())
    backend = Tokenizer(models.BPE(vocab={symbol: index for index, symbol in enumerate(alphabet)}, merges=[]))
    backend.pre_tokenizer = ByteLevel(add_prefix_space=False)
    backend.decoder = decoders.ByteLevel()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend)
    tokenizer.add_special_tokens({"additional_special_tokens": ["<|im_start|>", "<|im_end|>"]})
    tokenizer.eos_token = "<|im_end|>"
    tokenizer.chat_template = TEMPLATE
    return tokenizer


def _call(name, args, call_id):
    return json.dumps({
        "content": None,
        "tool_calls": [{"id": call_id, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}],
    })


def _generate():
    replies = [
        "Please water bed-2 every morning at 07:00 for 10 minutes.",
        _call("load_tool_group", {"group": "watering"}, "call_1"),
        _call("watering_set_schedule", {"bed": "bed-2", "time": "07:00", "minutes": 10}, "call_2"),
        json.dumps({"content": "Done: bed-2 is watered daily at 07:00 for 10 minutes.", "tool_calls": None}),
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
            scenario_key=SCENARIO_KEY,
            scenario=ScenarioLoader(SCENARIOS).get_scenario(SCENARIO_KEY),
            max_iterations=1,
            randomize_params=False,
        )
    assert pending == []
    return result, requests_seen


def _row(result):
    return {"metadata": result.example["metadata"], "conversation_trace": result.example["conversation_trace"]}


def _tool_names_in_prompt(text):
    block = re.search(r"<tools>\n(.*?)\n</tools>", text, re.DOTALL)
    assert block, "the rendered prompt has no <tools> block"
    return [json.loads(line)["function"]["name"] for line in block.group(1).split("\n")]


STARTING = ["garden_list_beds", "load_tool_group"]
LOADED = STARTING + ["watering_get_schedule", "watering_set_schedule"]


def test_generation_keeps_the_catalogue_and_schemas_out_of_messages():
    result, requests_seen = _generate()
    assert result.success, result.stage_failures
    conversations = result.example["conversations"]
    system = conversations[0]["content"]
    assert "load_tool_group" not in system and "watering" not in system
    assert [m["role"] for m in conversations] == ["system", "user", "assistant", "tool", "assistant", "tool", "assistant"]
    assert all(m["role"] != "user" or m is conversations[1] for m in conversations)
    # The teacher sees the schemas of the tools callable at each turn.
    first, second = (request["body"]["messages"][-1]["content"] for request in requests_seen[1:3])
    assert '"name": "load_tool_group"' in first and "watering_set_schedule" not in first
    assert '"name": "watering_set_schedule"' in second


def test_per_turn_rows_carry_the_tool_list_in_force_and_render_it():
    result, _ = _generate()
    stats = {}
    rows = proj._build_sft_turn_rows(Path("run.jsonl"), 0, _row(result), tool_loading_stats=stats)
    assert [row["metadata"]["turn_index"] for row in rows] == [1, 2, 3]
    assert stats == {"skipped_turns": 0, "dropped_episodes": 0}
    expected = [STARTING, LOADED, LOADED]
    for row, names in zip(rows, expected):
        assert isinstance(row["tools"], str)  # JSON text survives Arrow loading unchanged
        assert [tool["function"]["name"] for tool in json.loads(row["tools"])] == names

    tokenizer = _tokenizer()
    for row, names in zip(rows, expected):
        prepared = materialize_sft_example(
            tokenizer=tokenizer,
            record={"conversations": row["conversations"], "tools": row["tools"]},
            max_seq_length=100_000,
            assistant_only_loss=True,
        )
        text = tokenizer.decode(prepared.input_ids)
        assert _tool_names_in_prompt(text) == names
        assert prepared.drop_reason is None
        supervised = tokenizer.decode([token for token, label in zip(prepared.input_ids, prepared.labels) if label != -100])
        last = row["conversations"][-1]
        # The generation prompt ends with "<think>\n", so the trained span
        # starts right after it, exactly where the model starts generating.
        if last.get("tool_calls"):
            name = last["tool_calls"][0]["function"]["name"]
            assert supervised.startswith("\n</think>\n\n<tool_call>\n<function=" + name + ">\n<parameter=")
        else:
            assert supervised == "\n</think>\n\n" + last["content"] + "<|im_end|>"
        # Only the final assistant turn is trained: earlier calls stay masked.
        assert supervised.count("<tool_call>") <= 1
        assert supervised.endswith("<|im_end|>")


def test_full_projection_drops_episodes_whose_tool_list_changed():
    result, _ = _generate()
    stats = {}
    assert proj._build_sft_row(Path("run.jsonl"), 0, _row(result), tool_loading_stats=stats) is None
    assert stats["dropped_tool_list_episodes"] == 1


def test_env_grpo_refuses_tool_list_delivery():
    sys.path.insert(0, str(ROOT / "Trainers" / "grpo" / "src"))
    from env_rollout import EpisodeSpec, build_rollout_func

    scenario = ScenarioLoader(SCENARIOS).get_scenario(SCENARIO_KEY)
    spec = EpisodeSpec(prompt="p", prompt_messages=[], environment_config=scenario["environment"], task_context={}, scenario=SCENARIO_KEY)
    with pytest.raises(ValueError, match="does not support tool_loading delivery 'tool_list'"):
        build_rollout_func(registry={"p": spec}, env_training_cfg={}, use_vllm=False, runtime_support={"has_env_mask": True})
