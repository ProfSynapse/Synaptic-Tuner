"""An example that failed is in no training export as a good one.

``generate`` writes every example, also one that failed, and says why in
``metadata.labels.filter.stage_failures``. Some failures have no review and no
environment result of their own: a reply cut off at the token limit on the last
step fails the example after the environment has already passed.

The generating model and the judge are one fake server. No model runs.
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
from test_tool_loading_generation import fake_openai_server  # noqa: E402

from SynthChat.generator import ScenarioLoader  # noqa: E402
from SynthChat.scripts import find_failed_example_rows, project_rollout_datasets  # noqa: E402

# The last step stops in the middle of its thought.
CUT = {"content": "Done", "reasoning_content": "HALFTHOUGHT and th", "finish_reason": "length"}
EXPORTS = ("kto", "grpo", "sft", "dpo")


def _generate(tmp_path, monkeypatch, replies, final_judge=None, examples=1):
    """A whole ``generate`` run through the CLI. Returns the output file."""
    (tmp_path / "garden_reply.yaml").write_text(yaml.safe_dump(RUBRIC), encoding="utf-8")
    scenario = ScenarioLoader(SCENARIOS).get_scenario(NATIVE_SCENARIO)
    if final_judge:
        scenario = {**scenario, "final_judge": final_judge}
    (tmp_path / "scenarios").mkdir()
    (tmp_path / "scenarios" / "one.yaml").write_text(yaml.safe_dump({"scenarios": {"garden": scenario}}), encoding="utf-8")
    (tmp_path / "targets.json").write_text(json.dumps({"garden": examples}), encoding="utf-8")
    output = tmp_path / "run.jsonl"
    with fake_openai_server(replies) as (port, _, pending):
        _cli(monkeypatch, output, tmp_path, tmp_path / "targets.json", port=port)
    assert pending == []
    return output


def _export(output, monkeypatch, capsys, *flags):
    """The export script as a person runs it. Returns each export's rows."""
    folder = output.parent
    argv = ["project", "--input", str(output), "--canonical-output", str(folder / "canonical.jsonl")]
    argv += [flag for name in EXPORTS for flag in (f"--{name}-output", str(folder / f"{name}.jsonl"))]
    monkeypatch.setattr(sys, "argv", [*argv, *flags])
    assert project_rollout_datasets.main() == 0
    capsys.readouterr()
    return {name: [json.loads(line) for line in (folder / f"{name}.jsonl").read_text(encoding="utf-8").splitlines()] for name in EXPORTS}


PROJECTIONS = [
    (),
    ("--sft-projection", "per_turn"),
    ("--sft-projection", "per_turn", "--sft-include-earlier-reasoning", "--grpo-projection", "tool_turns"),
    ("--sft-projection", "per_turn", "--sft-transcript", "rollout", "--grpo-projection", "tool_turns", "--grpo-prompt-context", "prior_real_messages"),
]
JUDGED = {"judge": {"rubric": "garden_reply", "max_retries": 1}}


@pytest.mark.parametrize("final_judge", [None, JUDGED], ids=["no judge", "a judge that passes it"])
def test_a_reply_cut_off_on_the_last_step_is_in_no_training_export(tmp_path, monkeypatch, capsys, final_judge):
    replies = [USER, *NATIVE_REPLIES[:2], CUT, *([_verdict(1.0)] if final_judge else [])]
    output = _generate(tmp_path, monkeypatch, replies, final_judge)
    (row,) = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
    # The environment passed before the reply was cut off, and no review failed.
    assert row["metadata"]["environment"]["passed"] is True
    assert "native_reply_truncated" in row["metadata"]["labels"]["filter"]["stage_failures"]
    for flags in PROJECTIONS:
        exports = _export(output, monkeypatch, capsys, *flags)
        assert {name: len(rows) for name, rows in exports.items()} == dict.fromkeys(EXPORTS, 0), flags
        assert "HALFTHOUGHT" not in json.dumps(exports)


def test_a_good_example_is_exported_as_before(tmp_path, monkeypatch, capsys):
    output = _generate(tmp_path, monkeypatch, [USER, *NATIVE_REPLIES, _verdict(1.0)], JUDGED)
    counts = [{name: len(rows) for name, rows in _export(output, monkeypatch, capsys, *flags).items()} for flags in PROJECTIONS]
    assert counts == [
        {"kto": 1, "grpo": 1, "sft": 0, "dpo": 0},
        {"kto": 1, "grpo": 1, "sft": 3, "dpo": 0},
        {"kto": 1, "grpo": 2, "sft": 3, "dpo": 0},
        {"kto": 1, "grpo": 2, "sft": 3, "dpo": 0},
    ]


# ---------------------------------------------------------------------------
# Files that were exported before
# ---------------------------------------------------------------------------


def _find(monkeypatch, capsys, *flags):
    monkeypatch.setattr(sys, "argv", ["find", *flags])
    capsys.readouterr()
    code = find_failed_example_rows.main()
    return code, json.loads(capsys.readouterr().out)


def test_the_rows_an_earlier_export_took_from_a_failed_example_can_be_found(tmp_path, monkeypatch, capsys):
    output = _generate(tmp_path, monkeypatch, [USER, *NATIVE_REPLIES[:2], CUT, USER, *NATIVE_REPLIES], examples=2)
    flags = ("--sft-projection", "per_turn", "--grpo-projection", "tool_turns")
    files = [flag for name in ("sft", "grpo", "kto") for flag in ("--export", str(tmp_path / f"{name}.jsonl"))]
    sft, grpo, kto = files[1::2]

    code, report = _find(monkeypatch, capsys, "--rollouts", str(output))
    cut = {"run.jsonl:0": {"failed_stages": ["native_reply_truncated", "response"], "replies_cut_off": 1}}
    assert code == 1 and report == {"failed_examples_once_exported_as_good": cut}

    # As the export was: an example counted as good when its environment passed and no review failed.
    with monkeypatch.context() as earlier:
        earlier.setattr(
            project_rollout_datasets, "_is_quality_positive",
            lambda metadata: bool((metadata.get("environment") or {}).get("passed")) and not project_rollout_datasets._stage_failures(metadata),
        )
        _export(output, monkeypatch, capsys, *flags)
    for rollouts in (output, tmp_path / "canonical.jsonl"):
        code, report = _find(monkeypatch, capsys, "--rollouts", str(rollouts), *files)
        assert code == 1 and report["failed_examples_once_exported_as_good"] == cut
        assert report["exports"][sft] == {
            "rows": 6,
            "rows_from_failed_examples": ["run.jsonl:0:turn1", "run.jsonl:0:turn2", "run.jsonl:0:turn3"],
            "last_thought_stops_mid_sentence": ["run.jsonl:0:turn3"],
            "rows_with_half_a_character": [],
        }
        assert report["exports"][grpo]["rows_from_failed_examples"] == ["run.jsonl:0:turn:2", "run.jsonl:0:turn:4"]
        assert report["exports"][kto] == {
            "rows": 1, "rows_from_failed_examples": [], "last_thought_stops_mid_sentence": [], "rows_with_half_a_character": [],
        }
    # Without the examples only the hint is left.
    code, report = _find(monkeypatch, capsys, "--export", sft)
    hint = {"rows": 6, "last_thought_stops_mid_sentence": ["run.jsonl:0:turn3"], "rows_with_half_a_character": []}
    assert code == 0 and report == {"exports": {sft: hint}}

    # The export as it is now leaves nothing to find.
    _export(output, monkeypatch, capsys, *flags)
    code, report = _find(monkeypatch, capsys, "--rollouts", str(output), *files)
    assert code == 0 and [found["rows_from_failed_examples"] for found in report["exports"].values()] == [[], [], []]
    assert report["exports"][sft]["rows"] == 3


@pytest.mark.parametrize(
    ("thought", "stops"),
    [
        ("I need the watering group.", False), ("Is it bed-2?", False), ('It says "done."', False), ("Then: `set_schedule`", False),
        ("Steps:\n1. Load it.\n2. Set it.\n", False), ("Laden, dann setzen …", False), ("**Plan:** load it.**", False),
        ("HALFTHOUGHT and th", True), ("Load it, then", True), ("The time is 07", True),
    ],
)
def test_a_thought_that_stops_mid_sentence_is_told_from_a_finished_one(thought, stops):
    for message in ({"role": "assistant", "content": "Done.", "reasoning_content": thought}, {"role": "assistant", "content": f"<think>{thought}</think>Done."}):
        found = find_failed_example_rows.last_thought({"conversations": [{"role": "user", "content": "x"}, message]})
        assert found == thought and (not find_failed_example_rows._ENDS_A_SENTENCE.search(found.strip())) is stops
    assert find_failed_example_rows.last_thought({"conversations": [{"role": "assistant", "content": "Done."}]}) is None


# ---------------------------------------------------------------------------
# Half a character
# ---------------------------------------------------------------------------

# What is left of an emoji when a text is cut in the middle of it and written as JSON.
HALF = "\ud83d"


def _with_half_a_character(tmp_path, monkeypatch):
    """Three examples. The second has half a character in its last reply."""
    broken = {**NATIVE_REPLIES[2], "content": "Done: bed-2 is watered " + HALF}
    replies = [USER, *NATIVE_REPLIES, USER, *NATIVE_REPLIES[:2], broken, USER, *NATIVE_REPLIES]
    return _generate(tmp_path, monkeypatch, replies, examples=3)


def test_a_row_with_half_a_character_is_left_out_of_the_training_files_with_the_reason(tmp_path, monkeypatch, capsys):
    output = _with_half_a_character(tmp_path, monkeypatch)
    flags = ("--sft-projection", "per_turn", "--grpo-projection", "tool_turns", "--grpo-prompt-context", "prior_real_messages")
    folder = output.parent
    argv = ["project", "--input", str(output), "--canonical-output", str(folder / "canonical.jsonl")]
    argv += [flag for name in EXPORTS for flag in (f"--{name}-output", str(folder / f"{name}.jsonl"))]
    monkeypatch.setattr(sys, "argv", [*argv, *flags])
    capsys.readouterr()
    assert project_rollout_datasets.main() == 0
    summary = json.loads(capsys.readouterr().out)
    files = {name: (folder / f"{name}.jsonl").read_text(encoding="utf-8") for name in (*EXPORTS, "canonical")}
    # Only the rows that hold it: the second example's first two steps are whole.
    assert [json.loads(line)["source_example_id"] for line in files["sft"].splitlines()] == [
        "run.jsonl:0:turn1", "run.jsonl:0:turn2", "run.jsonl:0:turn3",
        "run.jsonl:1:turn1", "run.jsonl:1:turn2",
        "run.jsonl:2:turn1", "run.jsonl:2:turn2", "run.jsonl:2:turn3",
    ]
    assert summary["left_out_with_half_a_character"] == {"sft": ["run.jsonl:1:turn3"], "kto": ["run.jsonl:1"]}
    assert summary["sft_count"] == 8 and summary["kto_count"] == 2
    assert not any("\\ud83d" in files[name] for name in EXPORTS)
    # The record of everything keeps the example as it was made.
    assert files["canonical"].count("\\ud83d") > 0 and summary["canonical_count"] == 3


def test_the_training_files_load_although_an_example_had_half_a_character(tmp_path, monkeypatch, capsys):
    datasets = pytest.importorskip("datasets")
    output = _with_half_a_character(tmp_path, monkeypatch)
    _export(output, monkeypatch, capsys, "--sft-projection", "per_turn")
    for name, rows in (("sft", 8), ("kto", 2)):
        loaded = datasets.load_dataset("json", data_files=str(tmp_path / f"{name}.jsonl"), cache_dir=str(tmp_path / "cache"), split="train")
        assert len(loaded) == rows


def test_the_rows_with_half_a_character_in_an_earlier_export_can_be_found(tmp_path, monkeypatch, capsys):
    output = _with_half_a_character(tmp_path, monkeypatch)
    sft, kto = str(tmp_path / "sft.jsonl"), str(tmp_path / "kto.jsonl")
    # As the export was: every row written, also one that holds half a character.
    with monkeypatch.context() as earlier:
        earlier.setattr(project_rollout_datasets, "_without_half_characters", lambda output, rows, left_out: rows)
        _export(output, monkeypatch, capsys, "--sft-projection", "per_turn")
    code, report = _find(monkeypatch, capsys, "--export", sft, "--export", kto)
    assert code == 1
    assert report["exports"][sft]["rows"] == 9 and report["exports"][sft]["rows_with_half_a_character"] == ["run.jsonl:1:turn3"]
    assert report["exports"][kto]["rows_with_half_a_character"] == ["run.jsonl:1"]

    _export(output, monkeypatch, capsys, "--sft-projection", "per_turn")
    code, report = _find(monkeypatch, capsys, "--export", sft, "--export", kto)
    assert code == 0 and [found["rows_with_half_a_character"] for found in report["exports"].values()] == [[], []]


def test_half_a_character_in_the_request_takes_every_row_built_on_it_out(tmp_path, monkeypatch, capsys):
    # Half a character in the user's message is in every row of that example, in each kind of file.
    output = _generate(tmp_path, monkeypatch, [USER, *NATIVE_REPLIES, USER + " " + HALF, *NATIVE_REPLIES], examples=2)
    dpo = lambda turn, text: {"prompt": [{"role": "user", "content": text}], "source_example_id": f"run.jsonl:1:turn{turn}"}  # noqa: E731
    monkeypatch.setattr(
        project_rollout_datasets, "_build_dpo_rows",
        lambda path, line_index, row, *_: [dpo(1, HALF), dpo(2, "whole")] if line_index == 1 else [],
    )
    folder = output.parent
    argv = ["project", "--input", str(output), "--canonical-output", str(folder / "canonical.jsonl")]
    argv += [flag for name in EXPORTS for flag in (f"--{name}-output", str(folder / f"{name}.jsonl"))]
    monkeypatch.setattr(sys, "argv", [*argv, "--sft-projection", "per_turn", "--grpo-projection", "tool_turns"])
    capsys.readouterr()
    assert project_rollout_datasets.main() == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["left_out_with_half_a_character"] == {
        "kto": ["run.jsonl:1"],
        "grpo": ["run.jsonl:1:turn:2", "run.jsonl:1:turn:4"],
        "sft": ["run.jsonl:1:turn1", "run.jsonl:1:turn2", "run.jsonl:1:turn3"],
        "dpo": ["run.jsonl:1:turn1"],
    }
    ids = {name: [json.loads(line)["source_example_id"] for line in (folder / f"{name}.jsonl").read_text(encoding="utf-8").splitlines()] for name in EXPORTS}
    assert ids == {
        "kto": ["run.jsonl:0"],
        "grpo": ["run.jsonl:0:turn:2", "run.jsonl:0:turn:4"],
        "sft": ["run.jsonl:0:turn1", "run.jsonl:0:turn2", "run.jsonl:0:turn3"],
        "dpo": ["run.jsonl:1:turn2"],
    }
    assert {name: summary[f"{name}_count"] for name in EXPORTS} == {"kto": 1, "grpo": 2, "sft": 3, "dpo": 1}


def test_a_good_export_names_no_rows_with_half_a_character(tmp_path, monkeypatch, capsys):
    # A whole emoji is no half character.
    whole = {**NATIVE_REPLIES[2], "content": "Done: bed-2 is watered \U0001f331"}
    output = _generate(tmp_path, monkeypatch, [USER, *NATIVE_REPLIES[:2], whole])
    folder = output.parent
    argv = ["project", "--input", str(output), "--canonical-output", str(folder / "canonical.jsonl"), "--kto-output", str(folder / "kto.jsonl")]
    argv += ["--grpo-output", str(folder / "grpo.jsonl"), "--sft-output", str(folder / "sft.jsonl"), "--sft-projection", "per_turn"]
    monkeypatch.setattr(sys, "argv", argv)
    capsys.readouterr()
    assert project_rollout_datasets.main() == 0
    summary = json.loads(capsys.readouterr().out)
    assert "left_out_with_half_a_character" not in summary and summary["sft_count"] == 3
    assert "\\ud83c\\udf31" in (folder / "sft.jsonl").read_text(encoding="utf-8")
