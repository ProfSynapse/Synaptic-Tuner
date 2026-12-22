"""Training rows from second tries: only the new answer, as if it were the first.

Episodes come from a fake server; no model runs.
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

from test_judge_tries import BAD_REPLIES, GUIDANCE, RUBRIC, _generate, _verdict  # noqa: E402
from test_tool_list_reasoning import NATIVE_REPLIES, USER  # noqa: E402

from SynthChat.scripts import project_rollout_datasets as proj  # noqa: E402
from SynthChat.tries_file import TriesFile  # noqa: E402
from SynthChat.try_rows import retry_leaks  # noqa: E402
from shared.llm.exceptions import LLMResponseError  # noqa: E402


def _project(tmp_path, monkeypatch, capsys, examples, *flags):
    source = tmp_path / "run.jsonl"
    source.write_text("".join(json.dumps(example) + "\n" for example in examples), encoding="utf-8")
    outputs = {name: tmp_path / f"{name}.jsonl" for name in ("canonical", "kto", "grpo", "sft", "dpo")}
    argv = ["project", "--input", str(source), "--sft-projection", "per_turn", "--grpo-projection", "tool_turns"]
    for name, path in outputs.items():
        argv += [f"--{name}-output", str(path)]
    monkeypatch.setattr(sys, "argv", [*argv, "--sft-reasoning-required", "never", *flags])
    assert proj.main() == 0
    summary = json.loads(capsys.readouterr().out)
    return {name: [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()] for name, path in outputs.items()}, summary


@pytest.fixture(scope="module")
def examples(tmp_path_factory):
    """Generated once: tests copy before they change anything."""
    rubrics = tmp_path_factory.mktemp("rubrics")
    (rubrics / "garden_reply.yaml").write_text(yaml.safe_dump(RUBRIC), encoding="utf-8")
    judge = {"rubric": "garden_reply", "tries": 2}
    first, _ = _generate([USER, *NATIVE_REPLIES, _verdict(1.0)], rubrics, judge={"rubric": "garden_reply"})
    second, _ = _generate(
        [USER, *BAD_REPLIES, _verdict(0.2, GUIDANCE), *NATIVE_REPLIES, _verdict(1.0)], rubrics, judge=judge
    )
    failed, _ = _generate(
        [USER, *BAD_REPLIES, _verdict(0.2, GUIDANCE), *BAD_REPLIES, _verdict(0.3)], rubrics, judge=judge
    )
    return {"first": first.example, "second": second.example, "failed": failed.example}


def test_a_passed_retry_gives_the_rows_of_a_genuine_first_try(tmp_path, monkeypatch, capsys, examples):
    first, _ = _project(tmp_path, monkeypatch, capsys, [examples["first"]])
    second, summary = _project(tmp_path, monkeypatch, capsys, [examples["second"]])
    tries = examples["second"]["metadata"]["tries"]
    link = {"id": tries["id"], "number": 2, "previous_id": tries["attempts"][0]["id"]}
    for name in ("sft", "kto", "grpo"):
        assert first[name] and len(first[name]) == len(second[name])
        for genuine, retried in zip(first[name], second[name]):
            assert "try" not in genuine["metadata"]
            assert retried["metadata"].pop("try") == link
            # Messages, tool lists, reasoning and everything else: no difference at all.
            assert json.dumps(retried) == json.dumps(genuine)
    assert summary["failed_tries_left_out"] == 1 and "retries_refused" not in summary


def test_failed_tries_are_in_no_export_unless_asked_for(tmp_path, monkeypatch, capsys, examples):
    example = copy.deepcopy(examples["failed"])
    # As a failed environment would leave them: a KTO negative for any other rollout.
    for try_row in (example, example["metadata"]["tries"]["attempts"][0]["example"]):
        try_row["metadata"]["environment"]["passed"] = False
        try_row["metadata"]["environment"]["episode_trace"]["stop_reason"] = "text_response_before_completion"
        try_row["metadata"]["labels"]["filter"]["kto_candidate_label"] = False
    rows, summary = _project(tmp_path, monkeypatch, capsys, [example])
    assert [len(rows[name]) for name in ("canonical", "sft", "kto", "grpo", "dpo")] == [1, 0, 0, 0, 0]
    assert summary["failed_tries_left_out"] == 2

    rows, _ = _project(tmp_path, monkeypatch, capsys, [example], "--include-failed-tries")
    assert [(row["label"], row["source_example_id"], row["metadata"]["try"]["number"]) for row in rows["kto"]] == [
        (False, "run.jsonl:0:try1", 1), (False, "run.jsonl:0", 2),
    ]
    assert rows["sft"] == rows["grpo"] == rows["dpo"] == []


def test_an_interrupted_example_can_not_be_exported(tmp_path, monkeypatch, capsys):
    rubrics = tmp_path / "rubrics"
    rubrics.mkdir()
    (rubrics / "garden_reply.yaml").write_text(yaml.safe_dump(RUBRIC), encoding="utf-8")
    output = tmp_path / "interrupted.jsonl"
    with pytest.raises(LLMResponseError):
        _generate(
            [USER, *BAD_REPLIES, _verdict(0.2, GUIDANCE), NATIVE_REPLIES[0]], rubrics,
            judge={"rubric": "garden_reply", "tries": 2}, output=output,
        )
    assert not output.exists()
    # Even the file that holds its finished tries, projected by mistake, gives nothing.
    records = [json.loads(line) for line in TriesFile(output).path.read_text(encoding="utf-8").split("\n")[:-1]]
    assert [record["record"] for record in records] == ["job", "try"] and records[1]["episode_finished"] is False
    rows, summary = _project(tmp_path, monkeypatch, capsys, records, "--include-failed-tries")
    assert all(not exported for exported in rows.values()), summary


def _with(example, *, user=None, reply=None, reasoning=None, document=None):
    example = copy.deepcopy(example)
    trace = example["conversation_trace"]
    steps = [entry for entry in trace if entry["kind"] == "assistant_response"]
    if user is not None:
        next(entry for entry in trace if entry["role"] == "user")["content"] = user
    if reply is not None:
        steps[-1]["raw"]["content"] = reply
    if reasoning is not None:
        steps[-1]["raw"]["reasoning_content"] = reasoning
    if document is not None:
        steps[1]["raw"]["tool_calls"][0]["function"]["arguments"] = json.dumps({"files": [{"text": document}]})
    return example


@pytest.mark.parametrize(
    "change,where",
    [
        ({"reply": "Thanks, I've fixed the total."}, "reply"),
        ({"reply": "Thanks, I\u2019ve fixed the total."}, "reply"),
        ({"reply": "This time I included the length: 10 minutes."}, "reply"),
        ({"reply": "The updated answer is 10 minutes."}, "reply"),
        ({"reply": "Sorry about that. It is 10 minutes."}, "reply"),
        ({"reasoning": "The guidance says to give the length."}, "reasoning"),
        ({"reasoning": "In my previous attempt I left out the length."}, "reasoning"),
        ({"reasoning": "I must say which bed, when and for how long."}, "reasoning"),  # copied from the guidance
        ({"document": "Plan\n\nCorrected answer: 10 minutes."}, "arguments of watering_set_schedule"),
    ],
)
def test_an_answer_that_gives_the_retry_away_is_refused(tmp_path, monkeypatch, capsys, examples, change, where):
    leaky = _with(examples["second"], **change)
    rows, summary = _project(tmp_path, monkeypatch, capsys, [leaky])
    assert [len(rows[name]) for name in ("sft", "kto", "grpo", "dpo")] == [0, 0, 0, 0]
    refused = summary["retries_refused"]
    assert refused[0]["source_example_id"] == "run.jsonl:0" and refused[0]["leaks"][0]["where"] == where
    # The same words in a first try are nobody's business.
    assert retry_leaks(_with(examples["first"], **change)) == []


@pytest.mark.parametrize(
    "change",
    [
        {},
        {"user": "Please update the plan for bed-2 to 07:00.", "reply": "I've updated the plan. It now covers bed-2 at 07:00."},
        {"user": "You got the length wrong, can you correct it?", "reply": "Sorry, I've corrected it to 10 minutes."},
        {"user": "Water bed-2 again like last time.", "reply": "Done. This time it runs for 10 minutes."},
        {"user": "Draft a revised reply to Ana.", "reply": "Here is the revised reply to Ana."},
        {"user": "What does the customer feedback say about bed-2?", "reply": "The feedback says it is too dry."},
        {"document": "Watering plan\n\nLast updated in May."},
    ],
)
def test_ordinary_answers_pass_when_the_person_asked_for_a_change(examples, change):
    assert retry_leaks(_with(examples["second"], **change)) == []


def test_an_application_adds_patterns_for_its_own_language(tmp_path, monkeypatch, capsys, examples):
    leaky = _with(examples["second"], reply="Gracias, ya lo he corregido.")
    assert retry_leaks(leaky) == []
    rows, summary = _project(tmp_path, monkeypatch, capsys, [leaky], "--retry-leak-pattern", r"\bya lo he corregido\b")
    assert rows["sft"] == [] and summary["retries_refused"][0]["leaks"] == [{"where": "reply", "text": "ya lo he corregido"}]


def test_a_plain_rerun_is_not_searched_because_it_was_told_nothing(examples):
    example = _with(examples["second"], reply="The updated answer is 10 minutes.")
    example["metadata"]["tries"]["attempts"][-1]["guidance"] = None
    assert retry_leaks(example) == []
