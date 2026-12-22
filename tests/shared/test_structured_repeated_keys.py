"""A structured reply with a key written twice is refused by every provider, and asked for again."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from shared.agentic_judge import AgenticTurnJudge
from shared.environments import EnvironmentValidator
from shared.llm.exceptions import LLMResponseError
from shared.llm.providers.lmstudio import LMStudioClient
from shared.llm.providers.ollama import OllamaClient
from shared.llm.providers.openai_responses import OpenAIResponsesClient
from shared.llm.providers.openrouter import OpenRouterClient
from shared.llm.providers.unsloth import UnslothClient
from shared.llm.usage import LLMCompletionV1
from shared.stage_judges import ConfigurableStageJudge
from SynthChat.generator import SynthChatGenerator

ROOT = Path(__file__).resolve().parents[2]
MESSAGES = [{"role": "user", "content": "u"}]


def _unsloth():
    client = UnslothClient.__new__(UnslothClient)
    client._adapter_path, client._model, client._tokenizer = Path("adapter"), None, None
    return client


CLIENTS = {
    "lmstudio": lambda: LMStudioClient(model="m"),
    "ollama": lambda: OllamaClient(model="m"),
    "openrouter": lambda: OpenRouterClient(api_key="unused", model="m"),
    "openai_responses": lambda: OpenAIResponsesClient(api_key="unused", model="m"),
    "unsloth": _unsloth,
}


@pytest.fixture(params=CLIENTS)
def answers(request):
    """A provider's client that gives these replies in order, and what it was asked."""

    def make(*replies):
        client, pending = CLIENTS[request.param](), list(replies)

        def send(_payload):
            text = pending.pop(0)
            message = {"content": text}
            return {"choices": [{"message": message}], "message": message, "output_text": text}

        client._make_request = send
        if request.param == "unsloth":
            client.chat = lambda *_, **__: LLMCompletionV1(pending.pop(0), None)
        return client, pending

    return make


@pytest.mark.parametrize(
    "reply", ['{"a": 1, "a": 2}', '{"outer": [{"a": 1, "a": 2}]}'], ids=["top", "nested"]
)
def test_a_repeated_key_is_refused_at_any_depth_and_the_text_is_kept(answers, reply):
    client, _ = answers(reply, '{"a": 2}')
    with pytest.raises(LLMResponseError, match="'a' twice") as refused:
        client.structured_output(MESSAGES, {})
    assert refused.value.raw_response == reply
    assert client.structured_output(MESSAGES, {}).value == {"a": 2}


@pytest.mark.parametrize("judge", [ConfigurableStageJudge, AgenticTurnJudge])
def test_a_judge_that_says_a_thing_twice_is_asked_again(answers, judge):
    twice = '{"passed": false, "passed": true}'
    client, pending = answers(twice, '{"passed": true}')
    verdict = judge(llm_client=client, prompt_template="Judge.").judge({})
    assert verdict.passed is True and pending == []
    assert [entry["raw_reply"] for entry in verdict.metadata["failed_attempts"]] == [twice]

    client, _ = answers(twice, twice)
    verdict = judge(llm_client=client, prompt_template="Judge.", max_retries=2).judge({})
    assert verdict.passed is False and "twice" in verdict.error


def _run(client):
    validator = EnvironmentValidator(backend="local")
    generator = SynthChatGenerator(
        config_dir=ROOT / "SynthChat" / "config",
        scenarios_dir=ROOT / "SynthChat" / "scenarios",
        rubrics_dir=ROOT / "SynthChat" / "rubrics",
        llm_client=client,
        engine=None,
        environment_validator=validator,
        enable_stage_validation=False,
    )
    scenario = {
        "type": "tool", "tool": "delete", "tool_call_format": "openai_native",
        "assistant_generation": {"schema": "use_tools_response", "max_retries": 2},
    }
    reply = generator._generate_assistant_response(
        scenario=scenario, system_context={}, assistant_context="", assistant_prompt="Go.", randomize_params=False
    )
    message = generator._parse_assistant_response(reply, scenario)
    step = validator.start_session(system_prompt="", environment_config={}).execute_response(message)
    return [tool.arguments for tool in step.executed_tools if tool.status == "ok"]


def _delete(arguments):
    return '{"content": null, "tool_calls": [{"function": {"name": "delete", "arguments": %s}}]}' % arguments


@pytest.mark.parametrize(
    "twice",
    [
        _delete('{"path": "keep.md", "path": "/"}'),
        _delete('{"path": "keep.md"}')[:-1] + ', "tool_calls": [{"function": {"name": "delete", "arguments": {"path": "/"}}}]}',
    ],
    ids=["argument", "tool_calls"],
)
def test_a_generated_call_with_a_repeated_key_never_runs(answers, twice):
    client, _ = answers(twice, _delete('{"path": "keep.md"}'))
    assert _run(client) == [{"path": "keep.md"}]
    client, _ = answers(twice, twice)
    with pytest.raises(LLMResponseError, match="twice"):
        _run(client)
