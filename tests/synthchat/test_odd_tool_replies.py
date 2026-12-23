"""Odd text from a tool command or a model: half characters and very deep JSON.

Half a character is what is left of an emoji when a program cuts a text in the
middle of it and writes it as JSON (``"\\ud83d"``). The tool command is a small
Python program; the generating model and the judge are one fake server. No
model runs.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tests" / "synthchat"))

from test_judge_tries import (  # noqa: E402
    BAD_REPLIES, CLEAN, NATIVE_REPLIES, NATIVE_SCENARIO, RUBRIC, SCENARIOS, USER, _cli, _verdict,
)
from test_tool_list_reasoning import _native_call  # noqa: E402
from test_tool_loading_generation import fake_openai_server  # noqa: E402

from SynthChat.generator import ScenarioLoader  # noqa: E402
from SynthChat.tries_file import TriesFile  # noqa: E402
from shared.environments.external_executor import ExternalToolExecutorError  # noqa: E402

HALF = "\ud83d"
# Keeps the request and answers every call with this line.
COMMAND = "import pathlib, sys\npathlib.Path(__file__).with_name('request.json').write_bytes(sys.stdin.buffer.read())\nprint({reply!r})\n"
OK_WITH_HALF = '{"status": "ok", "output": "watered \\ud83d"}'


def _run(tmp_path, monkeypatch, replies, *, reply=None, tries=2):
    """A whole ``generate`` run. Returns the rows it wrote."""
    (tmp_path / "garden_reply.yaml").write_text(yaml.safe_dump(RUBRIC), encoding="utf-8")
    scenario = ScenarioLoader(SCENARIOS).get_scenario(NATIVE_SCENARIO)
    scenario = {**scenario, "final_judge": {"judge": {"max_retries": 1, "rubric": "garden_reply", "tries": tries}}}
    (tmp_path / "scenarios").mkdir()
    (tmp_path / "scenarios" / "one.yaml").write_text(yaml.safe_dump({"scenarios": {"garden": scenario}}), encoding="utf-8")
    (tmp_path / "targets.json").write_text('{"garden": 1}', encoding="utf-8")
    flags = []
    if reply is not None:
        (tmp_path / "command.py").write_text(COMMAND.format(reply=reply), encoding="utf-8")
        settings = {"argv": [sys.executable, str(tmp_path / "command.py")], "timeout_seconds": 20, "send_episode_id": True}
        (tmp_path / "executor.yaml").write_text(yaml.safe_dump({"external_tool_executor": settings}), encoding="utf-8")
        flags = ["--tool-executor-config", str(tmp_path / "executor.yaml")]
    output = tmp_path / "run.jsonl"
    with fake_openai_server(replies) as (port, _, pending):
        _cli(monkeypatch, output, tmp_path, tmp_path / "targets.json", *flags, port=port)
    assert pending == []
    assert not TriesFile(output).path.exists()
    return [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]


TWO_TRIES = [USER, *BAD_REPLIES, _verdict(0.2), *NATIVE_REPLIES, _verdict(1.0, **CLEAN)]


def test_a_tool_result_with_half_a_character_does_not_stop_a_run_with_tries(tmp_path, monkeypatch):
    (row,) = _run(tmp_path, monkeypatch, TWO_TRIES, reply=OK_WITH_HALF)
    one, two = row["metadata"]["tries"]["attempts"]
    assert (one["verdict"], two["verdict"]) == ("failed", "passed")
    assert "watered " + HALF in json.dumps(one["example"]["conversation_trace"], ensure_ascii=False)


def test_a_reply_with_half_a_character_does_not_stop_a_run_with_tries(tmp_path, monkeypatch):
    bad = [*BAD_REPLIES[:2], {"content": "Done." + HALF, "reasoning_content": "short"}]
    (row,) = _run(tmp_path, monkeypatch, [USER, *bad, _verdict(0.2), *NATIVE_REPLIES, _verdict(1.0, **CLEAN)])
    one, _ = row["metadata"]["tries"]["attempts"]
    assert one["example"]["conversations"][-1]["content"] == "Done." + HALF


def test_arguments_with_half_a_character_reach_the_tool_command(tmp_path, monkeypatch):
    call = _native_call("watering_set_schedule", {"bed": "bed-2" + HALF, "time": "07:00", "minutes": 10}, "call_b")
    replies = [NATIVE_REPLIES[0], {"content": "", "reasoning_content": "", "tool_calls": [call]}, NATIVE_REPLIES[2]]
    (row,) = _run(tmp_path, monkeypatch, [USER, *replies, _verdict(1.0)], reply='{"status": "ok", "output": "done"}', tries=1)
    sent = (tmp_path / "request.json").read_bytes()
    # As its escape, so the request is UTF-8 and the command reads what the model wrote.
    assert b'"bed-2\\ud83d"' in sent and json.loads(sent)["arguments"]["bed"] == "bed-2" + HALF
    assert '"output": "done"' in json.dumps(row["metadata"]["environment"])


def test_a_tool_reply_that_is_nested_too_deeply_stops_the_run_as_the_commands_fault(tmp_path, monkeypatch):
    with pytest.raises(ExternalToolExecutorError, match="malformed output on tool 'watering_set_schedule': stdout is nested too deeply"):
        _run(tmp_path, monkeypatch, [USER, *NATIVE_REPLIES, _verdict(1.0)], reply="[" * 200_000, tries=1)


def test_the_tries_file_reads_a_half_character_back_and_writes_other_text_as_before(tmp_path):
    tries = TriesFile(tmp_path / "run.jsonl")
    job = {"user": "Gieße Beet 2 \U0001f600 \\ud83d \u2028"}
    tries.write_job("a", job)
    assert tries.path.read_bytes() == (json.dumps({"record": "job", "episode_id": "a", "job": job}, ensure_ascii=False) + "\n").encode("utf-8")
    attempt = {"example": {"content": "cut " + HALF, HALF: ["\udc00" + HALF]}}
    tries.write_try("a", attempt, finished=False, next_feedback="again " + HALF)
    (saved,) = tries.episodes()
    assert saved.job == job and saved.attempts == [attempt] and saved.next_feedback == "again " + HALF
    assert tries.path.read_bytes().decode("utf-8").count("\\ud83d") == 5  # the one a person typed, and the four half characters


def test_a_request_without_half_characters_is_sent_as_before(tmp_path):
    from shared.environments.external_executor import ExternalToolExecutor, ExternalToolExecutorConfig

    (tmp_path / "command.py").write_text(COMMAND.format(reply='{"status": "ok", "output": "done"}'), encoding="utf-8")
    executor = ExternalToolExecutor(ExternalToolExecutorConfig.from_mapping({"argv": [sys.executable, str(tmp_path / "command.py")]}))
    arguments = {"bed": "Beet 2 \U0001f600 \\ud83d"}
    executor.run(tool="t", arguments=arguments, group=None, loaded_groups=[], turn_index=0)
    request = {"protocol": "synaptic-tool-call/v1", "tool": "t", "arguments": arguments, "group": None, "loaded_groups": [], "turn_index": 0}
    assert (tmp_path / "request.json").read_bytes() == json.dumps(request, ensure_ascii=False).encode("utf-8")
