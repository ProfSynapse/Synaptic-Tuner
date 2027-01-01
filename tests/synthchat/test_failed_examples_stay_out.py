"""An example that failed is in no training export as a good one.

``generate`` writes every example, also one that failed, and says why in
``metadata.labels.filter.stage_failures``. Some failures have no review and no
environment result of their own: a reply cut off at the token limit on the last
step fails the example after the environment has already passed.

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
from test_tool_list_reasoning import _native_call  # noqa: E402
from test_tool_loading_generation import fake_openai_server  # noqa: E402

from SynthChat.generator import ScenarioLoader  # noqa: E402
from SynthChat.scripts import find_failed_example_rows, project_rollout_datasets  # noqa: E402

# The last step stops in the middle of its thought.
CUT = {"content": "Done", "reasoning_content": "HALFTHOUGHT and th", "finish_reason": "length"}
EXPORTS = ("kto", "grpo", "sft", "dpo")


def _generate(tmp_path, monkeypatch, replies, final_judge=None, examples=1, note=False):
    """A whole ``generate`` run through the CLI. Returns the output file."""
    (tmp_path / "garden_reply.yaml").write_text(yaml.safe_dump(RUBRIC), encoding="utf-8")
    scenario = copy.deepcopy(ScenarioLoader(SCENARIOS).get_scenario(NATIVE_SCENARIO))
    if final_judge:
        scenario = {**scenario, "final_judge": final_judge}
    if note:
        # A free text field, so that a call can pass with any text in it.
        scenario["environment"]["tool_loading"]["tools"]["watering_set_schedule"]["parameters"]["properties"]["note"] = {"type": "string"}
    (tmp_path / "scenarios").mkdir()
    (tmp_path / "scenarios" / "one.yaml").write_text(yaml.safe_dump({"scenarios": {"garden": scenario}}), encoding="utf-8")
    (tmp_path / "targets.json").write_text(json.dumps({"garden": examples}), encoding="utf-8")
    output = tmp_path / "run.jsonl"
    with fake_openai_server(replies) as (port, _, pending):
        _cli(monkeypatch, output, tmp_path, tmp_path / "targets.json", port=port)
    assert pending == []
    return output


def _export_all(outputs, monkeypatch, capsys, *flags):
    """The export script as a person runs it. Returns its summary and each export's rows."""
    folder = outputs[0].parent
    argv = ["project", "--canonical-output", str(folder / "canonical.jsonl")]
    argv += [flag for output in outputs for flag in ("--input", str(output))]
    argv += [flag for name in EXPORTS for flag in (f"--{name}-output", str(folder / f"{name}.jsonl"))]
    monkeypatch.setattr(sys, "argv", [*argv, *flags])
    capsys.readouterr()
    assert project_rollout_datasets.main() == 0
    summary = json.loads(capsys.readouterr().out)
    return summary, {name: [json.loads(line) for line in (folder / f"{name}.jsonl").read_text(encoding="utf-8").splitlines()] for name in EXPORTS}


def _export(output, monkeypatch, capsys, *flags):
    return _export_all([output], monkeypatch, capsys, *flags)[1]


def _ids(rows):
    return {name: [row["source_example_id"] for row in rows[name]] for name in EXPORTS if rows[name]}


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
    # The record of everything keeps the example as it was made, and the summary says what that means.
    assert files["canonical"].count("\\ud83d") > 0 and summary["canonical_count"] == 3
    assert summary["canonical_half_characters"] == {"examples": ["run.jsonl:1"], "stops_datasets_from_loading_the_file": True}


def test_the_training_files_load_although_an_example_had_half_a_character(tmp_path, monkeypatch, capsys):
    datasets = pytest.importorskip("datasets")
    output = _with_half_a_character(tmp_path, monkeypatch)
    _export(output, monkeypatch, capsys, "--sft-projection", "per_turn")
    for name, rows in (("sft", 8), ("kto", 2)):
        loaded = datasets.load_dataset("json", data_files=str(tmp_path / f"{name}.jsonl"), cache_dir=str(tmp_path / "cache"), split="train")
        assert len(loaded) == rows
    # The half character was there: the canonical output still holds it. Whether `datasets` loads
    # that file depends on its version (3.6.0 doesn't, 5.0.1 does), so it isn't loaded here.
    assert "\\ud83d" in (tmp_path / "canonical.jsonl").read_text(encoding="utf-8")


def test_the_summary_tells_a_half_character_that_stops_loading_from_one_that_does_not(tmp_path, monkeypatch, capsys, good):
    datasets = pytest.importorskip("datasets")

    def as_text(metadata):
        # Only inside JSON kept as text: in the file it is a backslash and letters.
        metadata["scenario_note"] = json.dumps({"note": "x " + HALF})

    # Named by its own file and its place there, also with several input files.
    inputs = [_rollouts(tmp_path / "one.jsonl", good, None, None, None), _rollouts(tmp_path / "two.jsonl", good, None, as_text)]
    summary, _ = _export_all(inputs, monkeypatch, capsys, "--sft-projection", "per_turn")
    assert summary["canonical_half_characters"] == {"examples": ["two.jsonl:1"], "stops_datasets_from_loading_the_file": False}
    loaded = datasets.load_dataset("json", data_files=str(tmp_path / "canonical.jsonl"), cache_dir=str(tmp_path / "cache"), split="train")
    assert len(loaded) == 5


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



# ---------------------------------------------------------------------------
# Half a character inside JSON that a row keeps as text
# ---------------------------------------------------------------------------


def _decoded(value):
    """Every text in a row, with JSON kept as text read too. Written apart from the export's own search."""
    if isinstance(value, dict):
        return [text for pair in value.items() for part in pair for text in _decoded(part)]
    if isinstance(value, list):
        return [text for part in value for text in _decoded(part)]
    if not isinstance(value, str):
        return []
    try:
        inside = json.loads(value) if value.lstrip()[:1] in ("{", "[") else None
    except ValueError:
        inside = None
    return [value, *_decoded(inside)]


def _has_half(rows):
    return any("\ud800" <= letter <= "\udfff" for text in _decoded(rows) for letter in text)


def test_half_a_character_written_as_an_escape_in_tool_arguments_is_left_out_too(tmp_path, monkeypatch, capsys):
    # Native calls keep their arguments as JSON text. There the half character is a backslash and letters.
    call = _native_call("watering_set_schedule", {"bed": "bed-2", "time": "07:00", "minutes": 10, "note": "x " + HALF}, "call_b")
    assert "\\ud83d" in call["function"]["arguments"]
    replies = [USER, *NATIVE_REPLIES, USER, NATIVE_REPLIES[0], {**NATIVE_REPLIES[1], "tool_calls": [call]}, NATIVE_REPLIES[2]]
    output = _generate(tmp_path, monkeypatch, replies, examples=2, note=True)
    both = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
    assert [row["metadata"]["environment"]["passed"] for row in both] == [True, True]
    flags = ("--sft-projection", "per_turn", "--grpo-projection", "tool_turns")

    # As the export was: every row written.
    with monkeypatch.context() as earlier:
        earlier.setattr(project_rollout_datasets, "_without_half_characters", lambda output, rows, left_out: rows)
        _, rows = _export_all([output], monkeypatch, capsys, *flags)
    assert _has_half(rows["sft"]) and _has_half(rows["grpo"]) and len(rows["sft"]) == 6
    files = [flag for name in ("sft", "grpo", "kto") for flag in ("--export", str(tmp_path / f"{name}.jsonl"))]
    code, report = _find(monkeypatch, capsys, *files)
    assert code == 1 and [found["rows_with_half_a_character"] for found in report["exports"].values()] == [
        ["run.jsonl:1:turn2", "run.jsonl:1:turn3"], ["run.jsonl:1:turn:4"], [],
    ]

    summary, rows = _export_all([output], monkeypatch, capsys, *flags)
    # The step with the call and the step after it, which has the call as its context.
    assert summary["left_out_with_half_a_character"] == {"grpo": ["run.jsonl:1:turn:4"], "sft": ["run.jsonl:1:turn2", "run.jsonl:1:turn3"]}
    assert _ids(rows) == {
        "kto": ["run.jsonl:0", "run.jsonl:1"],  # the request and the last reply only
        "grpo": ["run.jsonl:0:turn:2", "run.jsonl:0:turn:4", "run.jsonl:1:turn:2"],
        "sft": ["run.jsonl:0:turn1", "run.jsonl:0:turn2", "run.jsonl:0:turn3", "run.jsonl:1:turn1"],
    }
    assert not _has_half(rows)
    # The count of accepted steps is the count of rows.
    assert summary["sft_reasoning"]["accepted"] == summary["sft_count"] == 4 and summary["sft_reasoning"]["half_a_character"] == 2
    code, report = _find(monkeypatch, capsys, *files)
    assert code == 0


def _call(arguments):
    return {"role": "assistant", "content": "", "tool_calls": [{"type": "function", "function": {"name": "note", "arguments": arguments}}]}


ASK = {"role": "user", "content": "Note it."}
# Where a row can hold it. Each makes a row from the half character.
PLACES = {
    "a message": lambda half: {"conversations": [{"role": "user", "content": "x " + half}]},
    "a system text": lambda half: {"conversations": [{"role": "system", "content": half}, ASK]},
    "a tool result": lambda half: {"conversations": [ASK, {"role": "tool", "content": json.dumps({"output": half})}]},
    "thinking": lambda half: {"conversations": [ASK, {"role": "assistant", "content": "Done.", "reasoning_content": half}]},
    "arguments": lambda half: {"conversations": [ASK, _call({"note": half})]},
    "a key in arguments": lambda half: {"conversations": [ASK, _call({"note" + half: "x"})]},
    "arguments kept as JSON text": lambda half: {"conversations": [ASK, _call(json.dumps({"note": half}))]},
    "a key in arguments kept as JSON text": lambda half: {"conversations": [ASK, _call(json.dumps({half: 1}))]},
    "a list kept as JSON text": lambda half: {"conversations": [ASK, _call(json.dumps(["x", half]))]},
    # Arguments that are one JSON string, as a model can write them. The code that renders a call reads them as JSON.
    "arguments that are one JSON string": lambda half: {"conversations": [ASK, _call(json.dumps("x " + half))]},
    "one JSON string after spaces": lambda half: {"conversations": [ASK, _call(" \n" + json.dumps("x " + half))]},
    "a JSON string inside a JSON string": lambda half: {"conversations": [ASK, _call(json.dumps(json.dumps(half)))]},
    "JSON text inside JSON text": lambda half: {"conversations": [ASK, _call(json.dumps({"payload": json.dumps({"note": half})}))]},
    "JSON text after spaces": lambda half: {"conversations": [ASK, _call("\n  " + json.dumps({"note": half}))]},
    "the tools column": lambda half: {"conversations": [ASK], "tools": [{"type": "function", "function": {"name": "note", "description": half}}]},
    "the tools column kept as JSON text": lambda half: {"conversations": [ASK], "tools": json.dumps([{"function": {"description": half}}])},
    "a DPO prompt": lambda half: {"prompt": [{"role": "user", "content": half}], "chosen": [_call("{}")], "rejected": [_call("{}")]},
    "a DPO chosen answer": lambda half: {"prompt": [ASK], "chosen": [_call(json.dumps({"note": half}))], "rejected": [_call("{}")]},
    "a DPO rejected answer": lambda half: {"prompt": [ASK], "chosen": [_call("{}")], "rejected": [_call(json.dumps({"note": half}))]},
    "a DPO rejected answer whose arguments are one JSON string": lambda half: {"prompt": [ASK], "chosen": [_call("{}")], "rejected": [_call(json.dumps(half))]},
    "a DPO chosen answer whose arguments are one JSON string": lambda half: {"prompt": [ASK], "chosen": [_call(json.dumps(half))], "rejected": [_call("{}")]},
    "the arguments GRPO expects": lambda half: {"prompt": "Note it.", "ground_truth_tool": "note", "ground_truth_args_json": json.dumps({"note": half})},
    "a KTO completion": lambda half: {"prompt": "Note it.", "completion": "x " + half, "label": True},
    "metadata": lambda half: {"conversations": [ASK], "metadata": {"seed_id": half}},
}
HALVES = {"the first half": "\ud83d", "the second half": "\udf31"}


@pytest.mark.parametrize("half", HALVES.values(), ids=HALVES)
@pytest.mark.parametrize("place", PLACES.values(), ids=PLACES)
def test_a_half_character_is_found_wherever_a_row_holds_it(tmp_path, monkeypatch, capsys, place, half):
    whole = {**place("x"), "source_example_id": "run.jsonl:0"}
    row = {**place(half), "source_example_id": "run.jsonl:1"}
    left_out = {}
    assert project_rollout_datasets._without_half_characters("sft", [whole, row], left_out) == [whole]
    assert left_out == {"sft": ["run.jsonl:1"]}
    # The script for files exported before finds the same row.
    (tmp_path / "old.jsonl").write_text("".join(json.dumps(item) + "\n" for item in (whole, row)), encoding="utf-8")
    code, report = _find(monkeypatch, capsys, "--export", str(tmp_path / "old.jsonl"))
    assert code == 1 and report["exports"][str(tmp_path / "old.jsonl")]["rows_with_half_a_character"] == ["run.jsonl:1"]


@pytest.mark.parametrize(
    "text",
    [
        "a whole emoji \U0001f331",
        json.dumps({"note": "a whole emoji \U0001f331"}),  # two escapes that make one character
        "text that says \\ud83d",  # a backslash and letters, in no JSON
        "{no JSON, and it says \\ud83d}",
        '"quoted" and then text that says \\ud83d',
        "[" * 100_000 + "]" * 100_000,  # JSON too deep to read
    ],
    ids=["a whole emoji", "a whole emoji as two escapes", "the escape as plain text", "a brace and no JSON", "a quote and no JSON", "very deep JSON"],
)
def test_text_without_a_half_character_is_kept(text):
    rows = [{"conversations": [ASK, _call(text), {"role": "assistant", "content": text}], "source_example_id": "run.jsonl:0"}]
    left_out = {}
    assert project_rollout_datasets._without_half_characters("sft", rows, left_out) == rows and left_out == {}


# ---------------------------------------------------------------------------
# What counts as failed
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def good(tmp_path_factory):
    """One example that passed, as ``generate`` wrote it."""
    with pytest.MonkeyPatch.context() as patch:
        output = _generate(tmp_path_factory.mktemp("good"), patch, [USER, *NATIVE_REPLIES])
    (line,) = output.read_text(encoding="utf-8").splitlines()
    assert json.loads(line)["metadata"]["labels"]["filter"]["stage_failures"] == []
    return line


def _rollouts(path, good, *changes):
    """A file of examples: the good one, each time with one change to its metadata (``None``: as it is)."""
    rows = []
    for change in changes:
        row = json.loads(good)
        if change:
            change(row["metadata"])
        rows.append(row)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return path


def _stage(name):
    return lambda metadata: metadata["labels"]["filter"]["stage_failures"].append(name)


def _review_failed(metadata):
    metadata.setdefault("stage_reviews", {})["final"] = {"stage": "final", "passed": False}


def _environment_failed(metadata):
    metadata["environment"]["passed"] = False


FLAGS = ("--sft-projection", "per_turn", "--grpo-projection", "tool_turns")
# Every stage that the PR text lists, and one that nobody has thought of yet.
STAGES = [
    "native_reply_truncated", "native_call_invalid", "response", "harness_review", "thinking", "system_generation",
    "system_prompt", "user", "environment_generation", "tool_loading_catalogue", "a_stage_added_later",
]


@pytest.mark.parametrize("change", [_review_failed, *map(_stage, STAGES)], ids=["a failed review", *STAGES])
def test_any_failed_stage_or_review_keeps_an_example_out(tmp_path, monkeypatch, capsys, good, change):
    # Its environment passed, and its label still says KTO positive.
    summary, rows = _export_all([_rollouts(tmp_path / "run.jsonl", good, change, None)], monkeypatch, capsys, *FLAGS)
    assert _ids(rows) == {
        "kto": ["run.jsonl:1"], "grpo": ["run.jsonl:1:turn:2", "run.jsonl:1:turn:4"],
        "sft": ["run.jsonl:1:turn1", "run.jsonl:1:turn2", "run.jsonl:1:turn3"],
    }
    # The summary says why there are fewer rows than examples.
    assert summary["failed_examples"] == 1 and summary["canonical_count"] == 2


def test_the_summary_counts_no_failed_examples_when_all_passed(tmp_path, monkeypatch, capsys, good):
    summary, rows = _export_all([_rollouts(tmp_path / "run.jsonl", good, None, None)], monkeypatch, capsys, *FLAGS)
    assert "failed_examples" not in summary and "canonical_half_characters" not in summary and len(rows["sft"]) == 6
    summary, _ = _export_all([_rollouts(tmp_path / "run.jsonl", good, _environment_failed, None)], monkeypatch, capsys, *FLAGS)
    assert summary["failed_examples"] == 1


# ---------------------------------------------------------------------------
# The script for files exported before, case by case
# ---------------------------------------------------------------------------


def _both(*changes):
    def change(metadata):
        for one in changes:
            one(metadata)
    return change


CUT_OFF = _stage("native_reply_truncated")


def test_only_examples_that_the_earlier_export_took_for_good_are_reported(tmp_path, monkeypatch, capsys, good):
    rollouts = _rollouts(
        tmp_path / "run.jsonl", good,
        None,  # passed
        CUT_OFF,  # failed, and the earlier export took it: the only one to report
        _both(CUT_OFF, _environment_failed),  # the earlier export left it out for its environment
        _both(CUT_OFF, _review_failed),  # and this one for its review
        _review_failed,
    )
    code, report = _find(monkeypatch, capsys, "--rollouts", str(rollouts))
    assert code == 1 and list(report["failed_examples_once_exported_as_good"]) == ["run.jsonl:1"]


def test_a_canonical_output_of_several_files_names_each_example_by_its_own_file(tmp_path, monkeypatch, capsys, good):
    one = _rollouts(tmp_path / "one.jsonl", good, None, CUT_OFF, None)
    two = _rollouts(tmp_path / "two.jsonl", good, CUT_OFF, None)
    # A blank line, as an editor can leave one, changes nothing.
    two.write_text(two.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    expected = ["one.jsonl:1", "two.jsonl:0"]
    with monkeypatch.context() as earlier:
        earlier.setattr(
            project_rollout_datasets, "_is_quality_positive",
            lambda metadata: bool((metadata.get("environment") or {}).get("passed")) and not project_rollout_datasets._stage_failures(metadata),
        )
        _export_all([one, two], monkeypatch, capsys, "--sft-projection", "per_turn")
    sft = str(tmp_path / "sft.jsonl")
    for rollouts in (("--rollouts", str(one), "--rollouts", str(two)), ("--rollouts", str(tmp_path / "canonical.jsonl"))):
        code, report = _find(monkeypatch, capsys, *rollouts, "--export", sft)
        assert code == 1 and list(report["failed_examples_once_exported_as_good"]) == expected
        assert report["exports"][sft]["rows"] == 15
        assert report["exports"][sft]["rows_from_failed_examples"] == [f"{name}:turn{turn}" for name in expected for turn in (1, 2, 3)]


def test_every_kind_of_row_id_leads_back_to_its_example(tmp_path, monkeypatch, capsys, good):
    rollouts = _rollouts(tmp_path / "run.jsonl", good, None, CUT_OFF, *[None] * 9)
    ids = [
        "run.jsonl:1", "run.jsonl:1:turn2", "run.jsonl:1:turn:4", "run.jsonl:1:try1", "run.jsonl:1:turn2:try1",  # from the failed one
        "run.jsonl:10", "run.jsonl:11:turn1", "run.jsonl:0", "other.jsonl:1", None,  # not from it
    ]
    export = tmp_path / "old.jsonl"
    export.write_text("".join(json.dumps({"conversations": [ASK], **({"source_example_id": name} if name else {})}) + "\n" for name in ids), encoding="utf-8")
    code, report = _find(monkeypatch, capsys, "--rollouts", str(rollouts), "--export", str(export))
    assert code == 1 and report["exports"][str(export)]["rows_from_failed_examples"] == ids[:5]


def test_a_row_without_an_id_is_named_by_its_line(tmp_path, monkeypatch, capsys):
    export = tmp_path / "old.jsonl"
    rows = [{"conversations": [ASK]}, {"conversations": [ASK], "tools": [{"function": {"description": HALF}}]}]
    export.write_text("\n".join(json.dumps(row) for row in rows) + "\n\n", encoding="utf-8")
    code, report = _find(monkeypatch, capsys, "--export", str(export))
    assert code == 1 and report["exports"][str(export)] == {"rows": 2, "last_thought_stops_mid_sentence": [], "rows_with_half_a_character": ["line 1"]}


def test_two_files_with_one_name_are_refused(tmp_path, monkeypatch, capsys, good):
    # Rows are named after their file, so the script would blame the wrong ones.
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    one = _rollouts(tmp_path / "a" / "run.jsonl", good, CUT_OFF)
    two = _rollouts(tmp_path / "b" / "run.jsonl", good, None)
    monkeypatch.setattr(sys, "argv", ["find", "--rollouts", str(one), "--rollouts", str(two)])
    with pytest.raises(SystemExit) as stopped:
        find_failed_example_rows.main()
    assert stopped.value.code == 2 and "two --rollouts files are called run.jsonl: check them one at a time" in capsys.readouterr().err


def test_duplicate_export_ids_make_a_canonical_audit_inconclusive(tmp_path, monkeypatch, capsys, good):
    # Two inputs with the same basename lose their distinct source paths in a
    # canonical output. On the earlier exporter the last KTO row was wrongly
    # included, but the finder reconstructs its ID as run.jsonl:4.
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    one = _rollouts(tmp_path / "a" / "run.jsonl", good, None, None, None)
    two = _rollouts(tmp_path / "b" / "run.jsonl", good, None, CUT_OFF)
    with monkeypatch.context() as earlier:
        earlier.setattr(
            project_rollout_datasets, "_is_quality_positive",
            lambda metadata: bool((metadata.get("environment") or {}).get("passed")) and not project_rollout_datasets._stage_failures(metadata),
        )
        _, rows = _export_all([one, two], monkeypatch, capsys, *FLAGS)
    assert _ids(rows)["kto"] == ["run.jsonl:0", "run.jsonl:1", "run.jsonl:2", "run.jsonl:0", "run.jsonl:1"]
    canonical = str(one.parent / "canonical.jsonl")
    kto = str(one.parent / "kto.jsonl")
    code, report = _find(monkeypatch, capsys, "--rollouts", canonical, "--export", kto)
    assert code == 2
    assert report["exports"][kto]["duplicate_source_example_ids"] == ["run.jsonl:0", "run.jsonl:1"]
    assert report["exports"][kto]["rows_from_failed_examples"] == []


def test_distinct_turn_and_try_ids_are_not_duplicate_rows(tmp_path, monkeypatch, capsys):
    one = tmp_path / "one.jsonl"
    two = tmp_path / "two.jsonl"
    ids = ["run.jsonl:0:turn1", "run.jsonl:0:turn2", "run.jsonl:0:try1", "run.jsonl:0:try2"]
    for path in (one, two):
        path.write_text("".join(json.dumps({"source_example_id": item}) + "\n" for item in ids), encoding="utf-8")
    code, report = _find(monkeypatch, capsys, "--export", str(one), "--export", str(two))
    assert code == 0
    assert all("duplicate_source_example_ids" not in found for found in report["exports"].values())
    # An actual repeated turn ID is ambiguous even without the rollouts.
    with one.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps({"source_example_id": ids[0]}) + "\n")
    code, report = _find(monkeypatch, capsys, "--export", str(one))
    assert code == 2 and report["exports"][str(one)]["duplicate_source_example_ids"] == [ids[0]]
