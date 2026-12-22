"""A broken call, or a sentence that only mentions one, never runs a tool."""
from __future__ import annotations

import json

import pytest

from Evaluator.behavior_validator import detect_response_type
from Evaluator.schema_validator import validate_assistant_response
from shared.environments import EnvironmentValidator
from shared.validation.parsing import parse_qwen_tool_calls, parse_response
from shared.verifiers.extraction import extract
from SynthChat.generator import SynthChatGenerator
from SynthChat.parsing import parse_assistant_response
from SynthChat.scripts.project_rollout_datasets import _tool_loading_mistake_turns

GOOD = {"name": "note", "arguments": {"text": "a\nb", "count": 2}}


def qwen(body) -> str:
    return f"<tool_call>\n{body if isinstance(body, str) else json.dumps(body)}\n</tool_call>"


READABLE = {
    "qwen": (qwen(GOOD), [GOOD]),
    "qwen-twice": (f"On it.\n{qwen(GOOD)}\n{qwen(GOOD)}", [GOOD, GOOD]),
    "qwen-arguments-as-text": (qwen({**GOOD, "arguments": json.dumps(GOOD["arguments"])}), [GOOD]),
    "qwen-raw-line-break": (qwen('{"name": "note", "arguments": {"text": "a\nb", "count": 2}}'), [GOOD]),
    "qwen-no-arguments": (qwen({"name": "list", "arguments": {}}), [{"name": "list", "arguments": {}}]),
    "mistral": ("[TOOL_CALLS] " + json.dumps([{**GOOD, "id": "abc"}, GOOD]), [GOOD, GOOD]),
    "chatml": ("On it.\n\ntool_call: note\narguments: " + json.dumps(GOOD["arguments"], indent=2), [GOOD]),
    "chatml-then-text": ("tool_call: note\narguments: " + json.dumps(GOOD["arguments"]) + "\nDone.", [GOOD]),
    "chatml-dashed-name": ("tool_call: my-note.v2\narguments: {}", [{"name": "my-note.v2", "arguments": {}}]),
    "markers-in-an-argument": (
        qwen({"name": "note", "arguments": {"text": "</tool_call> [TOOL_CALLS] tool_call: x\narguments: {}"}}),
        [{"name": "note", "arguments": {"text": "</tool_call> [TOOL_CALLS] tool_call: x\narguments: {}"}}],
    ),
}


@pytest.mark.parametrize(("reply", "calls"), READABLE.values(), ids=READABLE)
def test_complete_calls_are_read(reply, calls):
    parsed = parse_response(reply)
    assert parsed.unreadable_calls == []
    assert [{"name": call.name, "arguments": call.arguments} for call in parsed.tool_calls] == calls


@pytest.mark.parametrize(
    "reply",
    [
        "I will tool_call: clear now",
        "The log says tool_call: clear, but nothing happened.",
        "Use tool_call: with a name.",
        "Two arguments: {} and {}.",
    ],
)
def test_a_sentence_that_mentions_a_call_is_text(reply):
    parsed = parse_response(reply)
    assert parsed.tool_calls == [] and parsed.unreadable_calls == []
    assert parsed.text_content == reply


BROKEN = {
    "qwen-bare-word": qwen('{"name": "clear", "arguments": {"folder": tmp}}'),
    "qwen-name-from-an-argument": qwen('{"note": "x", "arguments": {"name": "clear"} oops}'),
    "qwen-cut-off": '<tool_call>\n{"name": "clear", "arguments": {"folder": "tm',
    "qwen-no-end": '<tool_call>\n{"name": "clear", "arguments": {}}',
    "qwen-good-then-cut-off": f'{qwen(GOOD)}\n<tool_call>\n{{"name": "clear"',
    "qwen-stray-end": f"{qwen(GOOD)}\n</tool_call>",
    "qwen-no-arguments-key": qwen({"name": "clear"}),
    "qwen-other-key": qwen({"name": "clear", "parameters": {"folder": "tmp"}}),
    "qwen-lost-argument": qwen({"name": "clear", "arguments": {}, "folder": "tmp"}),
    "qwen-null-arguments": qwen({"name": "clear", "arguments": None}),
    "qwen-list-arguments": qwen({"name": "clear", "arguments": ["tmp"]}),
    "qwen-key-twice": qwen('{"name": "clear", "arguments": {"folder": "a", "folder": "b"}}'),
    "qwen-not-a-number": qwen('{"name": "clear", "arguments": {"age": NaN}}'),
    "qwen-no-name": qwen({"arguments": {}}),
    "qwen-text-in-call": qwen(json.dumps(GOOD) + " or not"),
    "mistral-broken-arguments": '[TOOL_CALLS] [{"name": "clear", "arguments": "{oops"}]',
    "mistral-good-and-broken": "[TOOL_CALLS] " + json.dumps([GOOD, {"name": "clear", "arguments": "{oops"}]),
    "mistral-cut-off": '[TOOL_CALLS] [{"name": "clear", "arguments": {}}',
    "mistral-newer-form": '[TOOL_CALLS]clear[ARGS]{"folder": "tmp"}',
    "chatml-no-arguments": "tool_call: clear",
    "chatml-loose-arguments": "tool_call: clear\nfolder: tmp",
    "chatml-cut-off": 'tool_call: clear\narguments: {"folder": "tm',
    "chatml-nested-broken": 'tool_call: clear\narguments: {"folder": {"a": 1}, "b": }',
    "chatml-past-the-turn": "tool_call: clear\narguments: {}<|im_end|>\n<|im_start|>assistant\ntool_call: clear\narguments: {}",
    "chatml-in-a-sentence": "I would do tool_call: clear\narguments: {}",
}


@pytest.mark.parametrize("reply", BROKEN.values(), ids=BROKEN)
def test_a_broken_call_is_refused_and_runs_nothing(reply):
    parsed = parse_response(reply)
    assert parsed.tool_calls == []
    assert len(parsed.unreadable_calls) == 1

    session = EnvironmentValidator(backend="local").start_session(system_prompt="", environment_config={})
    step = session.execute_response(reply)
    assert step.executed_tools == []
    assert [issue.code for issue in step.issues] == ["unreadable_tool_call"]


def test_a_closing_tag_in_an_argument_never_empties_the_call():
    call = {"name": "delete", "arguments": {"path": "notes/</tool_call>.md"}}
    parsed = parse_response(qwen(call))
    assert (parsed.first_tool_call.name, parsed.first_tool_call.arguments) == ("delete", call["arguments"])
    (shown,) = parse_qwen_tool_calls(qwen(call))
    assert json.loads(shown["function"]["arguments"]) == call["arguments"]


def test_the_evaluator_still_counts_a_broken_call_as_a_try():
    assert detect_response_type(BROKEN["qwen-bare-word"]) == "tool_only"
    assert extract(BROKEN["qwen-bare-word"], mode="tool_call").found is False


def _structured(*arguments):
    return {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {"id": f"c{index}", "type": "function", "function": {"name": "note", "arguments": item}}
            for index, item in enumerate(arguments)
        ],
    }


def test_a_structured_call_with_broken_arguments_is_answered_but_not_run():
    session = EnvironmentValidator(backend="local").start_session(system_prompt="", environment_config={})
    step = session.execute_response(_structured('{"text": "a"}', '{"text": "a", "folder": "tm', "[1]", ""))
    # One answer per call, so results still line up with the calls.
    assert [tool.status for tool in step.executed_tools] == ["ok", "error", "error", "ok"]
    assert [tool.arguments for tool in step.executed_tools] == [{"text": "a"}, {}, {}, {}]
    assert "not valid JSON" in step.executed_tools[1].error


TOOL_LOADING = {
    "loader": {"name": "load_tools"},
    "starting_tools": ["note"],
    "groups": {"files": {"description": "Files.", "tools": ["delete"]}},
    "tools": {name: {"description": name, "parameters": {"type": "object"}} for name in ("note", "delete")},
    "presentation": {"delivery": "tool_list"},
}


@pytest.mark.parametrize("tool", ["note", "load_tools"])
@pytest.mark.parametrize("arguments", ['{"group": "files", "group": "files"}', '{"group": NaN}', '{"group": "fi'])
def test_with_tool_loading_an_unreadable_call_counts_as_wrong_arguments(tool, arguments):
    environment = {"loop": {"mode": "agentic"}, "tool_loading": TOOL_LOADING}
    session = EnvironmentValidator(backend="local").start_session(system_prompt="", environment_config=environment)
    message = _structured(arguments)
    message["tool_calls"][0]["function"]["name"] = tool
    step = session.execute_response(message)
    assert [tool.status for tool in step.executed_tools] == ["error"]
    assert "not valid JSON" in step.executed_tools[0].error
    assert json.loads(step.executed_tools[0].model_content)["error"] == "invalid_arguments"
    # A mistake: per-turn training rows leave such a turn out.
    assert [event["kind"] for event in step.tool_loading_events] == ["wrong_arguments"]
    assert session.tool_loading.loaded == []
    assert _tool_loading_mistake_turns(
        [{"kind": "assistant_response", "turn_index": 1, "tool_loading_events": step.tool_loading_events}]
    ) == {1}


def test_an_episode_never_repairs_or_invents_a_call():
    cut_off = _structured('{"text": "a", "folder": "tm')
    scenario = {"type": "tool", "tool": "clear"}

    def read(content):
        return parse_assistant_response(content, scenario, will_run=True)

    kept = read(json.dumps(cut_off))
    assert kept["tool_calls"][0]["function"]["arguments"] == '{"text": "a", "folder": "tm'
    assert not validate_assistant_response(kept).passed
    # Without an environment the old, lenient reading stays.
    repaired = parse_assistant_response(json.dumps(cut_off), scenario)
    assert json.loads(repaired["tool_calls"][0]["function"]["arguments"]) == {"text": "a", "folder": "tm"}

    for prose in ("I will do that.", 'Maybe fooManager_clear({"a": 1})?'):
        assert read(prose) == {"role": "assistant", "content": prose}
        assert parse_assistant_response(prose, scenario)["tool_calls"]

    broken = json.dumps(_structured("{}"))[:-3]
    assert not validate_assistant_response(read(broken)).passed
    assert read(json.dumps(_structured('{"text": "a"}')))["tool_calls"][0]["function"]["arguments"] == '{"text": "a"}'


AS_WRITTEN = {
    # (arguments as the model wrote them, what may run: None for nothing)
    "key-twice": ('{"path": "keep.md", "path": "/"}', None),
    "not-a-number": ('{"path": NaN}', None),
    "nested-arguments": ('{"command": "rm", "arguments": {"path": "/"}}', {"command": "rm", "arguments": {"path": "/"}}),
    "nested-arguments-as-text": ('{"arguments": "{\\"path\\": \\"/\\"}"}', {"arguments": '{"path": "/"}'}),
    "nested-function": ('{"function": {"arguments": {"path": "/"}}}', {"function": {"arguments": {"path": "/"}}}),
    "plain": ('{"path": "a\\nb"}', {"path": "a\nb"}),
}


def _generator(environment):
    generator = SynthChatGenerator.__new__(SynthChatGenerator)
    generator._wrapper_specs, generator.environment_validator = (), environment
    return generator


@pytest.mark.parametrize("as_text", [True, False], ids=["as-text", "as-object"])
@pytest.mark.parametrize(("written", "runs"), AS_WRITTEN.values(), ids=AS_WRITTEN)
def test_synthchat_hands_an_environment_the_arguments_as_the_model_wrote_them(written, runs, as_text):
    validator = EnvironmentValidator(backend="local")
    arguments = json.dumps(written) if as_text else written
    reply = '{"content": null, "tool_calls": [{"function": {"name": "delete", "arguments": %s}}]}' % arguments
    message = _generator(validator)._parse_assistant_response(reply, {})
    step = validator.start_session(system_prompt="", environment_config={}).execute_response(message)
    assert [tool.arguments for tool in step.executed_tools if tool.status == "ok"] == ([] if runs is None else [runs])
    if runs is None and not as_text:
        # The whole reply is unclear then: it fails validation and the model is asked again.
        assert not validate_assistant_response(message).passed


@pytest.mark.parametrize("environment", [None, EnvironmentValidator(backend="local")], ids=["no-environment", "environment"])
def test_synthchat_is_strict_whenever_an_environment_runs_the_calls(environment):
    message = _generator(environment)._parse_assistant_response("I will do that.", {"type": "tool", "tool": "clear"})
    assert bool(message.get("tool_calls")) is (environment is None)
