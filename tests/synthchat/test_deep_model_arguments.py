"""Tool arguments from the model that are nested very deeply.

A model that loops can write ``{"a": {"a": {"a": ...`` until its tokens run
out. Python can't read JSON that deep. The generating model and the judge are
one fake server. No model runs.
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

LEVELS = 100_000
DEEP = {
    "objects": '{"bed": ' * LEVELS + '"bed-2"' + "}" * LEVELS,
    "lists": '{"bed": ' + "[" * LEVELS + "]" * LEVELS + "}",
}
GOOD = [*NATIVE_REPLIES, _verdict(1.0)]


def _call(arguments):
    call = {"type": "function", "id": "call_b", "function": {"name": "watering_set_schedule", "arguments": arguments}}
    return {"content": "", "reasoning_content": "", "tool_calls": [call]}


def _run(tmp_path, monkeypatch, replies, *, examples=1):
    """A whole ``generate`` run. Returns the rows it wrote."""
    (tmp_path / "garden_reply.yaml").write_text(yaml.safe_dump(RUBRIC), encoding="utf-8")
    scenario = ScenarioLoader(SCENARIOS).get_scenario(NATIVE_SCENARIO)
    scenario = {**scenario, "final_judge": {"judge": {"max_retries": 1, "rubric": "garden_reply"}}}
    (tmp_path / "scenarios").mkdir()
    (tmp_path / "scenarios" / "one.yaml").write_text(yaml.safe_dump({"scenarios": {"garden": scenario}}), encoding="utf-8")
    (tmp_path / "targets.json").write_text(json.dumps({"garden": examples}), encoding="utf-8")
    output = tmp_path / "run.jsonl"
    with fake_openai_server(replies) as (port, _, pending):
        _cli(monkeypatch, output, tmp_path, tmp_path / "targets.json", port=port)
    assert pending == []
    return [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]


def _outcome(row):
    metadata = row["metadata"]
    return {
        "failed": metadata["labels"]["filter"]["stage_failures"],
        "native": metadata["environment"]["native_teacher"],
        "tools": [(tool["name"], tool["status"]) for tool in metadata["environment"]["executed_tools"]],
    }


# The model's mistake: the example fails where the call is, and its tool is not run.
MISTAKE = {
    "failed": ["environment", "final", "native_call_invalid", "response"],
    "native": {"steps": 2, "invalid_calls": 1, "truncated_replies": 0, "resend_reasoning": False},
    "tools": [("load_tool_group", "ok")],
}


@pytest.mark.parametrize("arguments", [*DEEP.values(), '{"bed": '], ids=[*DEEP, "JSON that stops early"])
def test_very_deep_arguments_are_the_models_mistake_and_the_run_goes_on(tmp_path, monkeypatch, capsys, arguments):
    replies = [USER, NATIVE_REPLIES[0], _call(arguments), _verdict(0.2), USER, *GOOD]
    bad, good = _run(tmp_path, monkeypatch, replies, examples=2)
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
    capsys.readouterr()
    assert project_rollout_datasets.main() == 0
    summary = json.loads(capsys.readouterr().out)
    assert (summary["canonical_count"], summary["sft_count"], summary["grpo_count"]) == (2, 3, 2)
    sft = [json.loads(line)["source_example_id"] for line in (tmp_path / "sft.jsonl").read_text(encoding="utf-8").splitlines()]
    assert sft == ["run.jsonl:1:turn1", "run.jsonl:1:turn2", "run.jsonl:1:turn3"]


def test_arguments_python_can_read_still_go_to_the_tool(tmp_path, monkeypatch):
    # 200 levels are wrong for this tool but readable: the tool refuses them and the model goes on.
    nested = '{"bed": ' * 200 + '"bed-2"' + "}" * 200
    (row,) = _run(tmp_path, monkeypatch, [USER, NATIVE_REPLIES[0], _call(nested), NATIVE_REPLIES[2], _verdict(0.2)])
    outcome = _outcome(row)
    assert outcome["native"]["invalid_calls"] == 0 and "native_call_invalid" not in outcome["failed"]
    assert outcome["tools"] == [("load_tool_group", "ok"), ("watering_set_schedule", "error")]
