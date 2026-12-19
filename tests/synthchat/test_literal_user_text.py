"""``prompts.user_text``: a scripted person message, sent word for word with no model call."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tests" / "synthchat"))

from test_tool_loading_generation import fake_openai_server  # noqa: E402

from SynthChat.generator import ScenarioLoader, SynthChatGenerator  # noqa: E402
from shared.environments import EnvironmentValidator  # noqa: E402
from shared.llm.providers.lmstudio import LMStudioClient  # noqa: E402

SCENARIOS = ROOT / "SynthChat" / "scenarios"
SCENARIO_KEY = "tool_loading_garden_watering_native"
SCRIPTED = "  Ugh, no. Water bed-2 at 07:00 — every morning, 10 minutes.\n"


def _call(name, args, call_id):
    return {"type": "function", "id": call_id, "function": {"name": name, "arguments": json.dumps(args)}}


REPLIES = [
    {"content": "", "reasoning_content": "Load watering.", "tool_calls": [_call("load_tool_group", {"group": "watering"}, "a")]},
    {"content": "", "reasoning_content": "", "tool_calls": [_call("watering_set_schedule", {"bed": "bed-2", "time": "07:00", "minutes": 10}, "b")]},
    {"content": "Done: bed-2 waters at 07:00 for 10 minutes every morning.", "reasoning_content": ""},
]


def _generate(prompts_change, replies):
    with fake_openai_server(list(replies)) as (port, requests_seen, pending):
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
        scenario = {**scenario, "prompts": {**scenario["prompts"], **prompts_change}}
        result = generator.generate_single(scenario_key=SCENARIO_KEY, scenario=scenario, max_iterations=1, randomize_params=False)
    return result, requests_seen, pending


def test_scripted_person_message_is_sent_word_for_word_without_a_model_call():
    result, requests_seen, pending = _generate({"user_text": SCRIPTED}, REPLIES)
    assert pending == []
    # Every request went to the assistant: none asked a model to write the person's message.
    assert len(requests_seen) == len(REPLIES)
    user_messages = [m for m in result.example["conversations"] if m["role"] == "user"]
    assert [m["content"] for m in user_messages] == [SCRIPTED]
    assert requests_seen[0]["body"]["messages"][1]["content"] == SCRIPTED


@pytest.mark.parametrize("bad", ["", "   ", 42])
def test_an_empty_or_non_text_user_text_fails_clearly(bad):
    with pytest.raises(ValueError, match="prompts.user_text must be a non-empty string"):
        _generate({"user_text": bad}, REPLIES)
