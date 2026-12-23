"""Tool arguments from the model that are nested very deeply.

A model that loops can write ``{"a": {"a": {"a": ...`` until its tokens run
out. Python reads, copies and writes nested data level by level and gives up
near 1,000 levels, so such a reply once stopped the whole run: when it was
read, or later when a judge's prompt or the output file was written. The
depth is counted on what was read. Brackets in plain text are no depth.
The generating model and the judge are one fake server. No model runs.
"""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tests" / "synthchat"))

from test_judge_tries import NATIVE_REPLIES, NATIVE_SCENARIO, RUBRIC, SCENARIOS, USER, _cli, _verdict  # noqa: E402
from test_tool_loading_generation import _assistant_call, fake_openai_server  # noqa: E402

from SynthChat.agentic import episode  # noqa: E402
from SynthChat.agentic.episode import (  # noqa: E402
    MAX_REPLY_DEPTH,
    NativeTeacher,
    arguments_too_deep,
    nested_too_deeply,
    validate_agentic_synthchat_response,
)
from SynthChat.generator import ScenarioLoader  # noqa: E402
from SynthChat.scripts import project_rollout_datasets  # noqa: E402

TEXT_SCENARIO = "tool_loading_garden_watering"
SHAPES = {
    "objects": lambda levels: '{"bed": ' * levels + '"bed-2"' + "}" * levels,
    "lists": lambda levels: '{"bed": ' + "[" * (levels - 1) + "]" * (levels - 1) + "}",
    "objects and lists": lambda levels: "".join('{"bed": ' if level % 2 == 0 else "[" for level in range(levels))
    + '"bed-2"' + "".join("}" if level % 2 == 0 else "]" for level in reversed(range(levels))),
    # A bracket inside a string closes nothing. A count of the brackets in the text never gets past 1 here.
    "objects with a brace in a string": lambda levels: '{"x": "}", "bed": ' * levels + '"bed-2"' + "}" * levels,
    "lists with a bracket in a string": lambda levels: '{"bed": ' + '["]", ' * (levels - 1) + '"x"' + "]" * (levels - 1) + "}",
}
GOOD = [*NATIVE_REPLIES, _verdict(1.0)]


def _call(arguments):
    call = {"type": "function", "id": "call_b", "function": {"name": "watering_set_schedule", "arguments": arguments}}
    return {"content": "", "reasoning_content": "", "tool_calls": [call]}


def _run(tmp_path, monkeypatch, replies, *flags, examples=1, scenario=NATIVE_SCENARIO, bed=None):
    """A whole ``generate`` run with a judge. Returns the rows it wrote. ``bed``: the bed the scenario asks for."""
    (tmp_path / "garden_reply.yaml").write_text(yaml.safe_dump(RUBRIC), encoding="utf-8")
    scenario = copy.deepcopy(ScenarioLoader(SCENARIOS).get_scenario(scenario))
    scenario = {**scenario, "final_judge": {"judge": {"max_retries": 1, "rubric": "garden_reply"}}}
    if bed is not None:
        (wanted,) = [check["arguments"] for check in scenario["environment"]["assertions"] if check["type"] == "tool_called"]
        wanted["bed"] = bed
    (tmp_path / "scenarios").mkdir()
    (tmp_path / "scenarios" / "one.yaml").write_text(yaml.safe_dump({"scenarios": {"garden": scenario}}), encoding="utf-8")
    (tmp_path / "targets.json").write_text(json.dumps({"garden": examples}), encoding="utf-8")
    output = tmp_path / "run.jsonl"
    with fake_openai_server(replies) as (port, _, pending):
        _cli(monkeypatch, output, tmp_path, tmp_path / "targets.json", *flags, port=port)
    assert pending == []
    return [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]


def _outcome(row):
    metadata = row["metadata"]
    return {
        "failed": metadata["labels"]["filter"]["stage_failures"],
        "native": metadata["environment"].get("native_teacher"),
        "tools": [(tool["name"], tool["status"]) for tool in metadata["environment"]["executed_tools"]],
    }


def _totals(capsys):
    return [line for line in capsys.readouterr().out.splitlines() if line.startswith(("Total generated", "Passed", "Failed"))]


# The model's mistake: the example fails where the call is, and its tool is not run.
MISTAKE = {
    "failed": ["environment", "final", "native_call_invalid", "response"],
    "native": {"steps": 2, "invalid_calls": 1, "truncated_replies": 0, "resend_reasoning": False},
    "tools": [("load_tool_group", "ok")],
}
# Just over the limit; where a judge's prompt gave up; where the output file did; where reading did; and far beyond.
DEPTHS = [MAX_REPLY_DEPTH + 1, 980, 1_500, 2_990, 3_100, 100_000]
TOO_DEEP = [pytest.param(SHAPES[shape](levels), id=f"{levels} levels of {shape}") for levels in DEPTHS for shape in SHAPES]


@pytest.mark.parametrize("arguments", [*TOO_DEEP, pytest.param('{"bed": ', id="JSON that stops early")])
def test_very_deep_arguments_are_the_models_mistake_and_the_run_goes_on(tmp_path, monkeypatch, capsys, arguments):
    replies = [USER, NATIVE_REPLIES[0], _call(arguments), _verdict(0.2), USER, *GOOD]
    bad, good = _run(tmp_path, monkeypatch, replies, examples=2)
    assert _totals(capsys) == ["Total generated: 2", "Passed: 1 (50.0%)", "Failed: 1 (50.0%)"]
    # The same as for arguments that are no JSON at all.
    assert _outcome(bad) == MISTAKE
    # The call is kept as the model wrote it.
    assert bad["conversation_trace"][-1]["role"] == "assistant" and arguments in bad["conversation_trace"][-1]["content"]
    assert _outcome(good)["failed"] == [] and good["metadata"]["environment"]["passed"] is True

    # The export reads the file and takes the good example only.
    argv = ["project", "--input", str(tmp_path / "run.jsonl"), "--canonical-output", str(tmp_path / "canonical.jsonl")]
    for name in ("kto", "grpo", "sft"):
        argv += [f"--{name}-output", str(tmp_path / f"{name}.jsonl")]
    monkeypatch.setattr(sys, "argv", [*argv, "--sft-projection", "per_turn", "--grpo-projection", "tool_turns"])
    assert project_rollout_datasets.main() == 0
    summary = json.loads(capsys.readouterr().out)
    assert (summary["canonical_count"], summary["sft_count"], summary["grpo_count"]) == (2, 3, 2)
    sft = [json.loads(line)["source_example_id"] for line in (tmp_path / "sft.jsonl").read_text(encoding="utf-8").splitlines()]
    assert sft == ["run.jsonl:1:turn1", "run.jsonl:1:turn2", "run.jsonl:1:turn3"]


def test_the_refusal_says_what_was_wrong():
    # What the model is told when a scenario lets it try the step again.
    teacher = NativeTeacher(client=None, config={})
    result = teacher.validate(_call(SHAPES["lists"](MAX_REPLY_DEPTH + 1)))
    assert result == {
        "passed": False, "tool_calls": [],
        "issues": [{"level": "error", "message": "malformed native tool call: 'watering_set_schedule' has arguments nested deeper than 500 levels"}],
    }
    assert teacher.invalid_calls == 1
    # Some servers send the arguments as an object. Refused ones stay in the reply as JSON text.
    reply = _call(json.loads(SHAPES["objects"](MAX_REPLY_DEPTH + 1)))
    assert teacher.validate(reply)["passed"] is False and teacher.invalid_calls == 2
    assert reply["tool_calls"][0]["function"]["arguments"] == json.dumps(json.loads(SHAPES["objects"](MAX_REPLY_DEPTH + 1)))
    reply = _call(json.loads(SHAPES["objects"](MAX_REPLY_DEPTH)))
    assert teacher.validate(reply)["passed"] is True and isinstance(reply["tool_calls"][0]["function"]["arguments"], dict)
    # Where the model writes the whole reply as text, any part of it can be too deep.
    reply = {"content": json.loads(SHAPES["objects"](MAX_REPLY_DEPTH + 4)), "tool_calls": None}
    assert validate_agentic_synthchat_response(reply) == {
        "passed": False, "tool_calls": [], "issues": [{"level": "error", "message": "the reply is nested deeper than 500 levels"}],
    }
    assert reply["content"] == json.dumps(json.loads(SHAPES["objects"](MAX_REPLY_DEPTH + 4)))


def test_a_check_that_runs_out_of_levels_refuses_the_reply_and_not_the_run(monkeypatch):
    # The checks for a format may read JSON that the reply keeps as text somewhere else.
    def check(message, context):
        return json.loads(message["content"])

    monkeypatch.setattr(episode, "validate_assistant_response", check)
    result = validate_agentic_synthchat_response({"content": SHAPES["objects"](100_000), "tool_calls": None})
    assert result["passed"] is False and result["issues"][0]["message"] == "the reply is nested deeper than 500 levels"


@pytest.mark.parametrize("workers", [[], ["--workers", "2"]], ids=["one at a time", "two workers"])
def test_the_example_is_in_the_file_and_in_the_totals_with_workers_too(tmp_path, monkeypatch, capsys, workers):
    # It once vanished: one example asked for, "Total generated: 0" printed and nothing written.
    (row,) = _run(tmp_path, monkeypatch, [USER, NATIVE_REPLIES[0], _call(SHAPES["objects"](1_500)), _verdict(0.2)], *workers)
    assert _totals(capsys) == ["Total generated: 1", "Passed: 0 (0.0%)", "Failed: 1 (100.0%)"]
    assert _outcome(row) == MISTAKE


@pytest.mark.parametrize("shape", ["objects", "lists", "objects with a brace in a string"])
@pytest.mark.parametrize("levels", [MAX_REPLY_DEPTH + 1, 1_500, 2_900])
def test_deep_arguments_sent_as_an_object_stay_in_the_example_as_text(tmp_path, monkeypatch, capsys, levels, shape):
    # Some servers send the arguments read already. Left as an object, they stopped the run when the judge's prompt was written.
    arguments = json.loads(SHAPES[shape](levels))
    (row,) = _run(tmp_path, monkeypatch, [USER, NATIVE_REPLIES[0], _call(arguments), _verdict(0.2)])
    assert _totals(capsys) == ["Total generated: 1", "Passed: 0 (0.0%)", "Failed: 1 (100.0%)"]
    assert _outcome(row) == MISTAKE
    assert row["conversation_trace"][-1]["raw"]["tool_calls"][0]["function"]["arguments"] == json.dumps(arguments)


@pytest.mark.parametrize("as_object", [False, True], ids=["as JSON text", "as an object"])
@pytest.mark.parametrize("shape", SHAPES)
def test_arguments_at_the_limit_still_go_to_the_tool(tmp_path, monkeypatch, shape, as_object):
    # Wrong for this tool but no deeper than allowed: the tool refuses them and the model goes on.
    nested = SHAPES[shape](MAX_REPLY_DEPTH)
    replies = [USER, NATIVE_REPLIES[0], _call(json.loads(nested) if as_object else nested), NATIVE_REPLIES[2], _verdict(0.2)]
    (row,) = _run(tmp_path, monkeypatch, replies)
    outcome = _outcome(row)
    assert outcome["native"]["invalid_calls"] == 0 and "native_call_invalid" not in outcome["failed"]
    assert outcome["tools"] == [("load_tool_group", "ok"), ("watering_set_schedule", "error")]


# ---------------------------------------------------------------------------
# Formats where the model writes its calls as text
# ---------------------------------------------------------------------------


def _text_call(arguments, as_text):
    """A call as the text formats get it, with the arguments as JSON text or as an object."""
    if as_text:
        return _assistant_call("watering_set_schedule", "ARGUMENTS", "call_2").replace('"\\"ARGUMENTS\\""', json.dumps(arguments))
    return _assistant_call("watering_set_schedule", "ARGUMENTS", "call_2").replace('"\\"ARGUMENTS\\""', arguments)


LOAD = _assistant_call("load_tool_group", {"group": "watering"}, "call_1")
DONE = json.dumps({"content": "Done.", "tool_calls": None})
# The example fails at the reply that was too deep, and its tool is not run.
REFUSED = {"failed": ["environment", "final", "response"], "native": None, "tools": [("load_tool_group", "ok")]}


@pytest.mark.parametrize("as_text", [True, False], ids=["arguments as JSON text", "arguments as an object"])
@pytest.mark.parametrize("shape", ["objects", "objects with a brace in a string", "lists with a bracket in a string"])
@pytest.mark.parametrize("levels", [MAX_REPLY_DEPTH + 1, 980, 1_500, 3_100, 100_000])
def test_a_very_deep_call_written_as_text_fails_the_example_and_not_the_run(tmp_path, monkeypatch, capsys, levels, shape, as_text):
    call = _text_call(SHAPES[shape](levels), as_text)
    assert json.loads(_text_call('{"bed": "bed-2"}', as_text))["tool_calls"][0]["function"]["arguments"] in ('{"bed": "bed-2"}', {"bed": "bed-2"})
    # Past about 3,000 levels the reply can't be read as JSON at all, so it counts as plain text and the model is asked once more.
    unreadable = not as_text and levels > 3_000
    replies = [USER, LOAD, call, *([DONE] if unreadable else []), _verdict(0.2)]
    (row,) = _run(tmp_path, monkeypatch, replies, scenario=TEXT_SCENARIO)
    assert _totals(capsys) == ["Total generated: 1", "Passed: 0 (0.0%)", "Failed: 1 (100.0%)"]
    assert _outcome(row) == {**REFUSED, "failed": ["environment", "final"] if unreadable else REFUSED["failed"]}
    assert row["metadata"]["environment"]["episode_trace"]["stop_reason"] == ("text_response_before_completion" if unreadable else "schema_validation_failed")


DEEP = SHAPES["objects"](1_500)
DEEP_PARTS = {
    # No object at all: a list is no valid set of arguments, at any depth.
    "arguments that are a bare list": _text_call("[" * 1_500 + "]" * 1_500, False),
    "a content that is an object": '{"content": ' + DEEP + ', "tool_calls": null}',
    "a key the reply should not have": '{"content": null, "tool_calls": null, "notes": ' + DEEP + "}",
    "a call whose name is an object": _assistant_call("NAME", {"bed": "bed-2"}, "call_2").replace('"NAME"', DEEP),
}


@pytest.mark.parametrize("reply", DEEP_PARTS.values(), ids=DEEP_PARTS)
def test_any_part_of_a_reply_written_as_text_can_be_too_deep(tmp_path, monkeypatch, capsys, reply):
    # Refused, and then kept as JSON text: left as an object, it stopped the run when the judge's prompt was written.
    (row,) = _run(tmp_path, monkeypatch, [USER, LOAD, reply, _verdict(0.2)], scenario=TEXT_SCENARIO)
    assert _totals(capsys) == ["Total generated: 1", "Passed: 0 (0.0%)", "Failed: 1 (100.0%)"]
    assert _outcome(row) == REFUSED
    assert row["metadata"]["environment"]["episode_trace"]["stop_reason"] == "schema_validation_failed"
    assert not nested_too_deeply(row, 40)


@pytest.mark.parametrize("as_text", [True, False], ids=["arguments as JSON text", "arguments as an object"])
@pytest.mark.parametrize("levels", [400, MAX_REPLY_DEPTH])
def test_a_call_written_as_text_that_is_not_too_deep_still_goes_to_the_tool(tmp_path, monkeypatch, levels, as_text):
    replies = [USER, LOAD, _text_call(SHAPES["objects"](levels), as_text), DONE, _verdict(0.2)]
    (row,) = _run(tmp_path, monkeypatch, replies, scenario=TEXT_SCENARIO)
    assert _outcome(row)["tools"] == [("load_tool_group", "ok"), ("watering_set_schedule", "error")]


# ---------------------------------------------------------------------------
# Brackets in plain text are no depth
# ---------------------------------------------------------------------------

BRACKETS = {
    # Each colour code of a terminal log opens a bracket and never closes it.
    "520 colour codes": "\x1b[32mok\x1b[0m " * 260,
    "520 half-open intervals": "[0, 1) " * 520,
    "600 brackets that close again": "[" * 600 + "]" * 600,
    "501 lines of code that print a brace": 'printf("{");\n' * 501,
}


@pytest.mark.parametrize("text", BRACKETS.values(), ids=BRACKETS)
@pytest.mark.parametrize("native", [True, False], ids=["native", "written as text"])
def test_a_good_call_with_many_brackets_in_an_argument_passes(tmp_path, monkeypatch, capsys, native, text):
    arguments = {"bed": text, "time": "07:00", "minutes": 10}
    if native:
        replies = [USER, NATIVE_REPLIES[0], _call(json.dumps(arguments)), NATIVE_REPLIES[2], _verdict(1.0)]
    else:
        replies = [USER, LOAD, _assistant_call("watering_set_schedule", arguments, "call_2"), DONE, _verdict(1.0)]
    (row,) = _run(tmp_path, monkeypatch, replies, scenario=NATIVE_SCENARIO if native else TEXT_SCENARIO, bed=text)
    assert _totals(capsys) == ["Total generated: 1", "Passed: 1 (100.0%)", "Failed: 0 (0.0%)"]
    assert _outcome(row)["failed"] == [] and _outcome(row)["tools"] == [("load_tool_group", "ok"), ("watering_set_schedule", "ok")]


@pytest.mark.parametrize("text", BRACKETS.values(), ids=BRACKETS)
@pytest.mark.parametrize("native", [True, False], ids=["native", "written as text"])
def test_a_good_final_answer_with_many_brackets_passes(tmp_path, monkeypatch, capsys, native, text):
    answer = "Done: bed-2 is watered every morning at 07:00 for 10 minutes. The log:\n" + text.strip()
    if native:
        replies = [USER, *NATIVE_REPLIES[:2], {"content": answer, "reasoning_content": ""}, _verdict(1.0)]
    else:
        watered = _assistant_call("watering_set_schedule", {"bed": "bed-2", "time": "07:00", "minutes": 10}, "call_2")
        replies = [USER, LOAD, watered, json.dumps({"content": answer, "tool_calls": None}), _verdict(1.0)]
    (row,) = _run(tmp_path, monkeypatch, replies, scenario=NATIVE_SCENARIO if native else TEXT_SCENARIO)
    assert _totals(capsys) == ["Total generated: 1", "Passed: 1 (100.0%)", "Failed: 0 (0.0%)"]
    assert _outcome(row)["failed"] == [] and row["conversations"][-1]["content"] == answer


# ---------------------------------------------------------------------------
# The count
# ---------------------------------------------------------------------------


def _nest(levels, leaf="x"):
    value = leaf
    for level in range(levels):
        value = {"a": value} if level % 2 else [value]
    return value


COUNTS = {
    "objects and lists at the limit": (_nest(MAX_REPLY_DEPTH), False),
    "objects and lists one level over": (_nest(MAX_REPLY_DEPTH + 1), True),
    # Counted in a loop: this would be too deep for a count that calls itself.
    "100,000 objects and lists": (_nest(100_000), True),
    # The depth can be anywhere, not only in the first item.
    "the depth in the last item of a list": (["x", 1, _nest(MAX_REPLY_DEPTH)], True),
    "the depth in the last value of an object": ({"a": "x", "b": 1, "c": _nest(MAX_REPLY_DEPTH)}, True),
    "the depth in the first item of a list": ([_nest(MAX_REPLY_DEPTH), 1, "x"], True),
    "a list of values at the limit": ([_nest(MAX_REPLY_DEPTH - 1)] * 3, False),
    "a tuple": ((_nest(MAX_REPLY_DEPTH),), True),
    # Text is one value, whatever brackets it holds.
    "text with brackets that never close": ("[" * 100_000, False),
    "text that is deep JSON": ("[" * 600 + "]" * 600, False),
    "text with brackets inside objects": (_nest(10, "[" * 100_000), False),
    "a usual call": ({"content": None, "tool_calls": [{"function": {"name": "t", "arguments": {"a": 1}}}]}, False),
    "nothing": (None, False),
    "a number": (7, False),
}


@pytest.mark.parametrize(("value", "too_deep"), COUNTS.values(), ids=COUNTS)
def test_depth_is_counted_through_objects_and_lists_and_not_in_text(value, too_deep):
    assert nested_too_deeply(value) is too_deep


ARGUMENTS = {
    "JSON text at the limit": (SHAPES["objects and lists"](MAX_REPLY_DEPTH), False),
    "JSON text one level over": (SHAPES["objects and lists"](MAX_REPLY_DEPTH + 1), True),
    "JSON text that Python can't read": (SHAPES["objects"](100_000), True),
    "an object at the limit": (json.loads(SHAPES["lists"](MAX_REPLY_DEPTH)), False),
    "an object one level over": (json.loads(SHAPES["lists"](MAX_REPLY_DEPTH + 1)), True),
    # The brace in each string closes nothing.
    "a brace in a string at each level": (SHAPES["objects with a brace in a string"](MAX_REPLY_DEPTH + 1), True),
    "a bracket in a string at each level": (SHAPES["lists with a bracket in a string"](MAX_REPLY_DEPTH + 1), True),
    "no JSON": ('{"bed": ', False),
    "no JSON, with a few brackets": ("[" * 600, False),
    # Python gives up before it sees that this is no JSON. Refused either way.
    "no JSON, with more brackets than Python can read": ("[" * 100_000, True),
    "JSON text whose values hold many brackets": (json.dumps({"bed": "[" * 100_000, "log": "\x1b[32m" * 600}), False),
    # JSON text inside JSON text is text there. Whoever reads it later has to check it.
    "deep JSON text as a value": (json.dumps({"bed": SHAPES["objects"](MAX_REPLY_DEPTH + 1)}), False),
    "no arguments": (None, False),
}


@pytest.mark.parametrize(("arguments", "too_deep"), ARGUMENTS.values(), ids=ARGUMENTS)
def test_arguments_are_read_before_their_depth_is_counted(arguments, too_deep):
    assert arguments_too_deep(arguments) is too_deep
