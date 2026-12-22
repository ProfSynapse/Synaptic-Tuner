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

from test_judge_tries import BAD_REPLIES, CLEAN, FAILED_MARK, RUBRIC, _generate, _verdict  # noqa: E402
from test_tool_list_reasoning import NATIVE_REPLIES, USER  # noqa: E402

from SynthChat.scripts import project_rollout_datasets as proj  # noqa: E402
from SynthChat.tries_file import TriesFile  # noqa: E402
from SynthChat.tries import OUTPUT_CHECK, THINKING_CHECK  # noqa: E402
from SynthChat.try_rows import is_unjudged  # noqa: E402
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
        [USER, *BAD_REPLIES, _verdict(0.2), *NATIVE_REPLIES, _verdict(1.0, **CLEAN)], rubrics, judge=judge
    )
    failed, _ = _generate(
        [USER, *BAD_REPLIES, _verdict(0.2), *BAD_REPLIES, _verdict(0.3, **CLEAN)], rubrics, judge=judge
    )
    unjudged, _ = _generate([USER, *BAD_REPLIES, "no idea"], rubrics, judge={"rubric": "garden_reply"})
    return {"first": first.example, "second": second.example, "failed": failed.example, "unjudged": unjudged.example}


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
    assert summary["failed_tries_left_out"] == 1 and "left_out_of_training" not in summary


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
            [USER, *BAD_REPLIES, _verdict(0.2), NATIVE_REPLIES[0]], rubrics,
            judge={"rubric": "garden_reply", "tries": 2}, output=output,
        )
    assert not output.exists()
    # Even the file that holds its finished tries, projected by mistake, gives nothing.
    records = [json.loads(line) for line in TriesFile(output).path.read_text(encoding="utf-8").split("\n")[:-1]]
    assert [record["record"] for record in records] == ["job", "try"] and records[1]["episode_finished"] is False
    rows, summary = _project(tmp_path, monkeypatch, capsys, records, "--include-failed-tries")
    assert all(not exported for exported in rows.values()), summary


@pytest.mark.parametrize("beside", [{**CLEAN, OUTPUT_CHECK: FAILED_MARK}, {**CLEAN, THINKING_CHECK: FAILED_MARK}, {}])
def test_a_right_answer_that_mentions_its_feedback_is_left_out_with_the_reason(tmp_path, monkeypatch, capsys, beside):
    rubrics = tmp_path / "rubrics"
    rubrics.mkdir()
    (rubrics / "garden_reply.yaml").write_text(yaml.safe_dump(RUBRIC), encoding="utf-8")
    result, _ = _generate(
        [USER, *BAD_REPLIES, _verdict(0.2), *NATIVE_REPLIES, _verdict(1.0, **beside)], rubrics,
        judge={"rubric": "garden_reply", "tries": 2},
    )
    assert result.success is True
    rows, summary = _project(tmp_path, monkeypatch, capsys, [result.example], "--include-failed-tries")
    assert [len(rows[name]) for name in ("sft", "grpo", "dpo")] == [0, 0, 0]
    # The flag asks for failed tries. This answer did not fail.
    assert all(row["metadata"]["try"]["number"] == 1 for row in rows["kto"])
    assert summary["left_out_of_training"] == [
        {"source_example_id": "run.jsonl:0", "reasons": result.example["metadata"]["tries"]["training"]["reasons"]}
    ]


def test_no_preference_pair_comes_from_a_try_that_had_feedback(tmp_path, monkeypatch, capsys, examples):
    proposal = {"role": "assistant", "content": "The example only said Done, so: 07:00 for 10 minutes."}
    review = {"turns": [{"turn_index": 3, "decision": "REPLACE", "proposal": proposal, "reason": "short"}]}
    first, second = copy.deepcopy(examples["first"]), copy.deepcopy(examples["second"])
    for example in (first, second):
        example["metadata"]["environment"]["harness_review"] = review
    rows, _ = _project(tmp_path, monkeypatch, capsys, [first])
    assert [row["rejected"] for row in rows["dpo"]] == [[{"role": "assistant", "content": proposal["content"]}]]
    # The same review of a guided try gives nothing, on either side, though the answer itself is fine.
    rows, _ = _project(tmp_path, monkeypatch, capsys, [second])
    assert rows["dpo"] == [] and rows["sft"]
    second["metadata"]["tries"]["attempts"][-1]["feedback_sent"] = None  # a plain rerun was told nothing
    rows, _ = _project(tmp_path, monkeypatch, capsys, [second])
    assert len(rows["dpo"]) == 1


def test_the_interactions_log_leaves_out_a_try_that_had_feedback(tmp_path):
    from SynthChat.generator import GenerationResult, SynthChatGenerator
    from SynthChat.services.interaction_logger import InteractionLogger

    log = InteractionLogger(output_dir=tmp_path)
    generator = SynthChatGenerator.__new__(SynthChatGenerator)
    generator.engine = type("Engine", (), {"interaction_logger": log})()

    def answer(private_text, name):
        text = "Done." if private_text is None else "The example said Done."
        log.log_judge_interaction(text, "{}", "style", 1.0, True)
        log.log_improver_interaction(text, text, "style", "response", 0.1, 1.0, True)
        if name == "breaks":
            raise RuntimeError("lost")
        return GenerationResult({}, name, 1, True, [])

    generator._generate_answer = answer
    generator._generate_try({"name": "first"}, None)
    generator._generate_try({"name": "second"}, "Below is an example answer")
    with pytest.raises(RuntimeError):
        generator._generate_try({"name": "breaks"}, "Below is an example answer")
    generator._generate_try({"name": "another first"}, None)
    lines = log.log_file.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 4 and not [line for line in lines if "The example said" in line]


def _as_failed_environment(example):
    """As a run that never did the task leaves it: a KTO negative, had it been judged."""
    example = copy.deepcopy(example)
    example["metadata"]["environment"]["passed"] = False
    example["metadata"]["environment"]["episode_trace"]["stop_reason"] = "text_response_before_completion"
    example["metadata"]["labels"]["filter"]["kto_candidate_label"] = False
    return example


def test_an_unjudged_answer_is_never_a_kto_row_even_with_one_try(tmp_path, monkeypatch, capsys, examples):
    unjudged = _as_failed_environment(examples["unjudged"])
    assert "tries" not in unjudged["metadata"]
    judged = _as_failed_environment(examples["first"])
    judge = {"passed": False, "score": None, "error": "not JSON", "feedback": "Judge call failed: not JSON"}
    hand_written = _as_failed_environment(examples["first"])
    hand_written["metadata"]["stage_reviews"]["final"] = {"stage": "final", "passed": False, "enforce": True, "judge": judge}
    rows, _ = _project(tmp_path, monkeypatch, capsys, [unjudged, judged, hand_written], "--include-failed-tries")
    assert [(row["source_example_id"], row["label"]) for row in rows["kto"]] == [("run.jsonl:1", False)]
    assert is_unjudged(hand_written["metadata"]) and not is_unjudged(judged["metadata"]) and not is_unjudged({})


def test_a_record_that_does_not_say_it_may_be_used_is_left_out(tmp_path, monkeypatch, capsys, examples):
    example = copy.deepcopy(examples["second"])
    del example["metadata"]["tries"]["training"]
    rows, summary = _project(tmp_path, monkeypatch, capsys, [example])
    assert not any(rows[name] for name in ("sft", "kto", "grpo", "dpo"))
    assert summary["left_out_of_training"][0]["reasons"] == ["nothing says that it may be used"]
