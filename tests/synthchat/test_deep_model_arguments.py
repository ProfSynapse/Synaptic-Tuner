"""Tool arguments from the model that are nested very deeply.

A model that loops can write ``{"a": {"a": {"a": ...`` until its tokens run
out. Python reads, copies and writes nested data level by level and gives up
near 1,000 levels, so such a reply once stopped the whole run: when it was
read, or later when a judge's prompt or the output file was written. The
generating model and the judge are one fake server. No model runs.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tests" / "synthchat"))

from test_judge_tries import NATIVE_REPLIES, NATIVE_SCENARIO, RUBRIC, SCENARIOS, USER, _cli, _verdict  # noqa: E402
from test_tool_loading_generation import _assistant_call, fake_openai_server  # noqa: E402

from SynthChat.agentic.episode import MAX_REPLY_DEPTH, NativeTeacher, nested_too_deeply, validate_agentic_synthchat_response  # noqa: E402
from SynthChat.generator import ScenarioLoader  # noqa: E402
from SynthChat.scripts import project_rollout_datasets  # noqa: E402

TEXT_SCENARIO = "tool_loading_garden_watering"
SHAPES = {
    "objects": lambda levels: '{"bed": ' * levels + '"bed-2"' + "}" * levels,
    "lists": lambda levels: '{"bed": ' + "[" * (levels - 1) + "]" * (levels - 1) + "}",
    "objects and lists": lambda levels: "".join('{"bed": ' if level % 2 == 0 else "[" for level in range(levels))
    + '"bed-2"' + "".join("}" if level % 2 == 0 else "]" for level in reversed(range(levels))),
}
GOOD = [*NATIVE_REPLIES, _verdict(1.0)]


def _call(arguments):
    call = {"type": "function", "id": "call_b", "function": {"name": "watering_set_schedule", "arguments": arguments}}
    return {"content": "", "reasoning_content": "", "tool_calls": [call]}


def _run(tmp_path, monkeypatch, replies, *flags, examples=1, scenario=NATIVE_SCENARIO):
    """A whole ``generate`` run with a judge. Returns the rows it wrote."""
    (tmp_path / "garden_reply.yaml").write_text(yaml.safe_dump(RUBRIC), encoding="utf-8")
    scenario = ScenarioLoader(SCENARIOS).get_scenario(scenario)
    scenario = {**scenario, "final_judge": {"judge": {"max_retries": 1, "rubric": "garden_reply"}}}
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
    # Some servers send the arguments as an object.
    result = teacher.validate(_call(json.loads(SHAPES["objects"](MAX_REPLY_DEPTH + 1))))
    assert result["passed"] is False and teacher.invalid_calls == 2
    assert teacher.validate(_call(json.loads(SHAPES["objects"](MAX_REPLY_DEPTH))))["passed"] is True
    reply = {"content": SHAPES["objects"](MAX_REPLY_DEPTH + 1)}
    assert validate_agentic_synthchat_response(reply) == {
        "passed": False, "tool_calls": [], "issues": [{"level": "error", "message": "the reply is nested deeper than 500 levels"}],
    }


@pytest.mark.parametrize("workers", [[], ["--workers", "2"]], ids=["one at a time", "two workers"])
def test_the_example_is_in_the_file_and_in_the_totals_with_workers_too(tmp_path, monkeypatch, capsys, workers):
    # It once vanished: one example asked for, "Total generated: 0" printed and nothing written.
    (row,) = _run(tmp_path, monkeypatch, [USER, NATIVE_REPLIES[0], _call(SHAPES["objects"](1_500)), _verdict(0.2)], *workers)
    assert _totals(capsys) == ["Total generated: 1", "Passed: 0 (0.0%)", "Failed: 1 (100.0%)"]
    assert _outcome(row) == MISTAKE


@pytest.mark.parametrize("shape", SHAPES)
def test_arguments_at_the_limit_still_go_to_the_tool(tmp_path, monkeypatch, shape):
    # Wrong for this tool but no deeper than allowed: the tool refuses them and the model goes on.
    nested = SHAPES[shape](MAX_REPLY_DEPTH)
    (row,) = _run(tmp_path, monkeypatch, [USER, NATIVE_REPLIES[0], _call(nested), NATIVE_REPLIES[2], _verdict(0.2)])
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


@pytest.mark.parametrize("as_text", [True, False], ids=["arguments as JSON text", "arguments as an object"])
@pytest.mark.parametrize("levels", [MAX_REPLY_DEPTH + 1, 1_500, 3_100, 100_000])
def test_a_very_deep_call_written_as_text_fails_the_example_and_not_the_run(tmp_path, monkeypatch, capsys, levels, as_text):
    call = _text_call(SHAPES["objects"](levels), as_text)
    assert json.loads(_text_call('{"bed": "bed-2"}', as_text))["tool_calls"][0]["function"]["arguments"] in ('{"bed": "bed-2"}', {"bed": "bed-2"})
    # Past about 3,000 levels the reply can't be read as JSON at all, so it counts as plain text and the model is asked once more.
    unreadable = not as_text and levels > 3_000
    replies = [USER, LOAD, call, *([DONE] if unreadable else []), _verdict(0.2)]
    (row,) = _run(tmp_path, monkeypatch, replies, scenario=TEXT_SCENARIO)
    assert _totals(capsys) == ["Total generated: 1", "Passed: 0 (0.0%)", "Failed: 1 (100.0%)"]
    outcome = _outcome(row)
    assert outcome["tools"] == [("load_tool_group", "ok")]
    assert outcome["failed"] == (["environment", "final"] if unreadable else ["environment", "final", "response"])
    assert row["metadata"]["environment"]["episode_trace"]["stop_reason"] == ("text_response_before_completion" if unreadable else "schema_validation_failed")


@pytest.mark.parametrize("as_text", [True, False], ids=["arguments as JSON text", "arguments as an object"])
def test_a_call_written_as_text_that_is_not_too_deep_still_goes_to_the_tool(tmp_path, monkeypatch, as_text):
    replies = [USER, LOAD, _text_call(SHAPES["objects"](400), as_text), DONE, _verdict(0.2)]
    (row,) = _run(tmp_path, monkeypatch, replies, scenario=TEXT_SCENARIO)
    assert _outcome(row)["tools"] == [("load_tool_group", "ok"), ("watering_set_schedule", "error")]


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
    "brackets in text at the limit": ("[" * MAX_REPLY_DEPTH + "]" * MAX_REPLY_DEPTH, False),
    "brackets in text one level over": ("[" * (MAX_REPLY_DEPTH + 1), True),
    "braces in text, closed and one more": ("{" * MAX_REPLY_DEPTH + "x" + "}" * MAX_REPLY_DEPTH + "{", False),
    # Brackets that close what was never opened don't make room for more.
    "closing brackets first": ("]" * 50 + "[" * (MAX_REPLY_DEPTH + 1), True),
    "many brackets side by side": ("[]" * 10_000 + "{}" * 10_000, False),
    # Text inside objects counts on top of them.
    "text inside objects at the limit": (_nest(10, "[" * (MAX_REPLY_DEPTH - 10)), False),
    "text inside objects one level over": (_nest(10, "[" * (MAX_REPLY_DEPTH - 9)), True),
    "a usual call": ({"content": None, "tool_calls": [{"function": {"name": "t", "arguments": {"a": 1}}}]}, False),
    "nothing": (None, False),
    "a number": (7, False),
}


@pytest.mark.parametrize(("value", "too_deep"), COUNTS.values(), ids=COUNTS)
def test_depth_is_counted_through_objects_lists_and_brackets_in_text(value, too_deep):
    assert nested_too_deeply(value) is too_deep
