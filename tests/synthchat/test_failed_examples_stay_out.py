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
from SynthChat.scripts import project_rollout_datasets  # noqa: E402

# The last step stops in the middle of its thought.
CUT = {"content": "Done", "reasoning_content": "HALFTHOUGHT and th", "finish_reason": "length"}
EXPORTS = ("kto", "grpo", "sft", "dpo")


def _generate(tmp_path, monkeypatch, replies, final_judge=None):
    """A whole ``generate`` run through the CLI. Returns the output file."""
    (tmp_path / "garden_reply.yaml").write_text(yaml.safe_dump(RUBRIC), encoding="utf-8")
    scenario = ScenarioLoader(SCENARIOS).get_scenario(NATIVE_SCENARIO)
    if final_judge:
        scenario = {**scenario, "final_judge": final_judge}
    (tmp_path / "scenarios").mkdir()
    (tmp_path / "scenarios" / "one.yaml").write_text(yaml.safe_dump({"scenarios": {"garden": scenario}}), encoding="utf-8")
    (tmp_path / "targets.json").write_text('{"garden": 1}', encoding="utf-8")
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
