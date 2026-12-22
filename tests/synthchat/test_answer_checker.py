"""Checks by the operator's own command: ``final_judge.checks`` with ``command: true``.

The commands are small Python programs; the generating model and the judge are
one fake server. No model runs.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tests" / "synthchat"))

from test_judge_tries import (  # noqa: E402
    BAD_REPLIES, CLEAN, EXAMPLE, NATIVE_REPLIES, NATIVE_SCENARIO, PLAIN, RUBRIC, SCENARIOS, USER, _generator, _verdict,
)
from test_tool_loading_generation import fake_openai_server  # noqa: E402

from SynthChat.checks import checks_of, plain_conversation  # noqa: E402
from SynthChat.generator import ScenarioLoader  # noqa: E402
from SynthChat.tries import DEFAULT_FEEDBACK_TEMPLATE  # noqa: E402
from shared.environments import EnvironmentValidator  # noqa: E402
from shared.environments.answer_checker import AnswerChecker  # noqa: E402
from shared.environments.external_executor import (  # noqa: E402
    ExternalExecutorConfigError, ExternalToolExecutor, ExternalToolExecutorConfig, ExternalToolExecutorError,
)

TOTAL = {"id": "total", "name": "The time is there", "feedback": "The reply leaves out the time.", "command": True}
SAYS_BED = {
    "id": "bed", "name": "The bed is there", "feedback": "Say which bed.",
    "assertion": {"type": "tool_called", "tool": "watering_set_schedule"},
}
# Fails a reply without the time, and keeps every request.
CHECKER = """
import json, pathlib, sys
request = json.loads(sys.stdin.buffer.read().decode("utf-8"))
with (pathlib.Path(__file__).parent / "seen.jsonl").open("a", encoding="utf-8") as seen:
    seen.write(json.dumps(request) + "\\n")
right = bool(request["conversation"]) and "07:00" in request["conversation"][-1]["content"]
answer = {"result": "pass"} if right else {"result": "fail", "detail": "secret detail 07:00"}
print(json.dumps({"checks": {check: answer for check in request["checks"]}}))
"""


@pytest.fixture
def folder(tmp_path):
    (tmp_path / "garden_reply.yaml").write_text(yaml.safe_dump(RUBRIC), encoding="utf-8")
    return tmp_path


def _checker(folder, body=CHECKER, checks=("total",), **settings):
    (folder / "checker.py").write_text(body, encoding="utf-8")
    raw = {"argv": [sys.executable, str(folder / "checker.py")], "timeout_seconds": 20, "checks": list(checks), **settings}
    return AnswerChecker.from_mapping(raw)


def _run(replies, folder, checker, *, checks=(TOTAL,), validator=None, scenario=None, tries=2, prepare=None):
    scenario = scenario or ScenarioLoader(SCENARIOS).get_scenario(NATIVE_SCENARIO)
    judge = {"max_retries": 1, "rubric": "garden_reply", "tries": tries}
    scenario = {**scenario, "final_judge": {"checks": list(checks), "judge": judge}}
    with fake_openai_server(replies) as (port, seen, pending):
        generator = _generator(port, folder, folder / "run.jsonl", validator)
        generator.answer_checker = checker
        if prepare:
            prepare(generator)
        result = generator.generate_single(scenario_key="watering", scenario=scenario, max_iterations=1, randomize_params=False)
    assert pending == []
    return result, [json.dumps(request["body"], ensure_ascii=False) for request in seen]


def _requests(folder):
    return [json.loads(line) for line in (folder / "seen.jsonl").read_text(encoding="utf-8").splitlines()]


def _checks(example):
    return example["metadata"]["stage_reviews"]["final"]["checks"]


def test_the_command_fails_an_answer_the_judge_passed_and_the_next_try_gets_only_the_sentence(folder):
    executor = ExternalToolExecutor(ExternalToolExecutorConfig(argv=("unused",), tools=(), send_episode_id=True))
    result, requests = _run(
        [USER, *BAD_REPLIES, _verdict(1.0), *NATIVE_REPLIES, _verdict(1.0, **CLEAN)], folder, _checker(folder),
        checks=(TOTAL, SAYS_BED), validator=EnvironmentValidator(backend="local", external_executor=executor),
    )
    assert result.success, result.stage_failures
    one, two = result.example["metadata"]["tries"]["attempts"]
    assert (one["verdict"], two["verdict"]) == ("failed", "passed")
    line = f"| - {TOTAL['name']}: {TOTAL['feedback']}"
    assert two["feedback_sent"] == DEFAULT_FEEDBACK_TEMPLATE.replace("{example}", EXAMPLE).replace("{feedback}", line)
    # Saved in the scenario's order, next to the judge's own verdict.
    saved = one["example"]["metadata"]["stage_reviews"]["final"]
    assert [(check["id"], check["result"]) for check in saved["checks"]] == [("total", "fail"), ("bed", "pass")]
    assert saved["checks"][0]["detail"] == "secret detail 07:00" and saved["judge"]["passed"] is True
    # No model gets the detail, and the judge gets nothing of the checks at all.
    assert "secret detail" not in "".join(requests)
    assert TOTAL["name"] not in requests[4] + requests[8] and TOTAL["feedback"] not in requests[4] + requests[8]

    first, second = _requests(folder)
    assert first["protocol"] == "synaptic-answer-check/v1" and first["scenario"] == "watering" and first["checks"] == ["total"]
    ids = [try_["metadata"]["environment"]["episode_id"] for try_ in (one["example"], result.example)]
    assert [first["episode_id"], second["episode_id"]] == ids and len(set(ids)) == 2
    calls = [message["tool_calls"][0] for message in first["conversation"] if "tool_calls" in message]
    assert calls[1] == {"name": "watering_set_schedule", "arguments": {"bed": "bed-2", "time": "07:00", "minutes": 10}}
    assert [message["role"] for message in first["conversation"]] == [
        "system", "user", "assistant", "tool", "assistant", "tool", "assistant"
    ]
    # Neither the model's thinking nor the private feedback.
    assert "I need the watering group" not in json.dumps(first) and "EXAMPLE ANSWER" not in json.dumps(second)


BROKEN = {
    "crash": ("import sys; sys.stderr.write('my password'); sys.exit(3)", "exited with code 3"),
    "no json": ("print('hello')", "not one JSON object"),
    "other shape": ("print('{\"total\": \"pass\"}')", "expected"),
    "missing check": ("print('{\"checks\": {}}')", "asked for ['total'] and answered []"),
    "another check": ("print('{\"checks\": {\"total\": {\"result\": \"pass\"}, \"x\": {\"result\": \"pass\"}}}')", "answered"),
    "unknown result": ("print('{\"checks\": {\"total\": {\"result\": \"ok\"}}}')", "'total' needs a result"),
    "detail not text": ("print('{\"checks\": {\"total\": {\"result\": \"fail\", \"detail\": 1}}}')", "detail of 'total' must be a text"),
    # The last one would have counted: a fail turned into a pass.
    "check twice": (
        "print('{\"checks\": {\"total\": {\"result\": \"fail\"}, \"total\": {\"result\": \"pass\"}}}')",
        'the key "total" is there twice',
    ),
    "result twice": ("print('{\"checks\": {\"total\": {\"result\": \"fail\", \"result\": \"pass\"}}}')", 'the key "result" is there twice'),
    "checks twice": ("print('{\"checks\": {}, \"checks\": {\"total\": {\"result\": \"pass\"}}}')", 'the key "checks" is there twice'),
    "nested too deeply": ("print('{\"checks\": ' + '[' * 200000)", "nested too deeply"),
    "half a character in a key": ("print('{\"checks\": {\"\\\\ud83d\": {\"result\": \"pass\"}}}')", "answered ["),
    "too slow": ("import time; time.sleep(30)", "timed out after 1s"),
}


@pytest.mark.parametrize(("body", "detail"), BROKEN.values(), ids=BROKEN)
def test_a_broken_command_is_no_verdict_and_never_a_fail(folder, body, detail):
    checker = _checker(folder, body, timeout_seconds=1 if "sleep" in body else 20)
    result, _ = _run([USER, *BAD_REPLIES, _verdict(1.0)], folder, checker)
    tries = result.example["metadata"]["tries"]
    assert tries["verdict"] == "unjudged" and len(tries["attempts"]) == 1 and result.success is False
    [check] = _checks(result.example)
    assert check["result"] == "error" and detail in check["detail"]
    # What it wrote to stderr may hold anything, so it isn't saved.
    assert "my password" not in json.dumps(result.example)


def test_a_broken_command_does_not_undo_a_fail(folder):
    fails = {**SAYS_BED, "assertion": {"type": "tool_not_called", "tool": "watering_set_schedule"}}
    result, _ = _run([USER, *BAD_REPLIES, _verdict(1.0)], folder, _checker(folder, "raise SystemExit(1)"), checks=(TOTAL, fails), tries=1)
    assert [check["result"] for check in _checks(result.example)] == ["error", "fail"]
    assert "unjudged" not in result.example["metadata"]["stage_reviews"]["final"] and result.stage_failures == ["final"]


def test_the_command_also_checks_answers_without_the_tool_loop(folder):
    _run(["When?", "At 07:00.", _verdict(1.0)], folder, _checker(folder), scenario=PLAIN)
    [request] = _requests(folder)
    assert request["episode_id"] is None and request["conversation"][-1] == {"role": "assistant", "content": "At 07:00."}


HALF_EMOJI = 'print(\'{"checks": {"total": {"result": "fail", "detail": "cut here \\\\ud83d"}}}\')'


def test_half_a_character_in_a_detail_is_replaced_and_the_verdict_stays(folder):
    # What JSON.stringify writes for a text cut in the middle of an emoji. It can't be saved as UTF-8.
    result, _ = _run([USER, *BAD_REPLIES, _verdict(1.0), *BAD_REPLIES, _verdict(1.0)], folder, _checker(folder, HALF_EMOJI))
    one, two = result.example["metadata"]["tries"]["attempts"]
    assert (one["verdict"], two["verdict"]) == ("failed", "failed")
    assert [check["detail"] for check in _checks(result.example)] == ["cut here \ufffd"]
    json.dumps(result.example, ensure_ascii=False).encode("utf-8")


def test_a_conversation_that_can_not_be_sent_is_no_verdict(folder):
    checker = _checker(folder)
    deep: list = []
    for _ in range(100_000):
        deep = [deep]
    with pytest.raises(ExternalToolExecutorError, match="nested too deeply"):
        checker.run(["total"], scenario="s", episode_id=None, conversation=[{"role": "assistant", "content": "", "tool_calls": deep}])
    written = "[" * 100_000
    trace = [{"role": "assistant", "kind": "assistant_response", "raw": {"tool_calls": [{"function": {"name": "a", "arguments": written}}]}}]
    assert plain_conversation({"conversation_trace": trace})[0]["tool_calls"] == [{"name": "a", "arguments": written}]


class _HidesTheTime:
    profile_name = "mask_only"

    def sanitize_payload(self, payload, *, scope_key=None):
        def walk(value):
            if isinstance(value, str):
                return value.replace("07:00", "[TIME]")
            if isinstance(value, list):
                return [walk(item) for item in value]
            return {key: walk(item) for key, item in value.items()} if isinstance(value, dict) else value

        return walk(payload), [{"path": "somewhere", "detection": {"labels": ["time"], "span_count": 1}}]


def test_a_detail_goes_through_the_privacy_step_of_the_output(folder):
    def scrub_the_output(generator):
        generator._privacy_settings = {"enabled": True, "profile": "mask_only", "apply_to": {"generated_output": True}}
        generator._privacy_preprocessor_factory = lambda **_: _HidesTheTime()

    fails = {**SAYS_BED, "assertion": {"type": "file_contains", "path": "nope.md", "text": "07:00"}}
    for prepare, detail in ((scrub_the_output, "secret detail [TIME]"), (None, "secret detail 07:00")):
        result, _ = _run([USER, *BAD_REPLIES, _verdict(1.0)], folder, _checker(folder), checks=(TOTAL, fails), tries=1, prepare=prepare)
        command, assertion = _checks(result.example)
        assert command["detail"] == detail and command["result"] == "fail"
        assert ("07:00" in json.dumps([result.example["conversations"], assertion])) is (prepare is None)


def test_the_command_only_runs_for_a_scenario_that_asks(folder):
    result, _ = _run([USER, *NATIVE_REPLIES, _verdict(1.0)], folder, _checker(folder), checks=(SAYS_BED,))
    assert result.success and not (folder / "seen.jsonl").exists()


def test_a_conversation_looks_the_same_in_every_tool_format():
    trace = [
        {"role": "user", "kind": "history_user", "content": "Before."},
        {"role": "assistant", "kind": "assistant_response", "content": "stringified", "raw": {
            "content": None, "reasoning_content": "private",
            "tool_calls": [{"function": {"name": "a", "arguments": {"x": 1}}}, {"function": {"name": "b", "arguments": "{broken"}}],
        }},
        {"role": "user", "kind": "tool_feedback", "content": "result"},
        {"role": "user", "kind": "validation_feedback", "content": "try again"},
        {"role": "user", "kind": "judge_feedback", "content": "hm"},
        {"role": "user", "kind": "final_text_request", "content": "now answer"},
        {"role": "assistant", "kind": "assistant_response", "content": "Done.", "raw": {"content": "Done."}},
    ]
    assert plain_conversation({"conversation_trace": trace}) == [
        {"role": "user", "content": "Before.", "earlier": True},
        {"role": "assistant", "content": "", "tool_calls": [{"name": "a", "arguments": {"x": 1}}, {"name": "b", "arguments": "{broken"}]},
        {"role": "tool", "content": "result"},
        {"role": "assistant", "content": "Done."},
    ]


# ---------------------------------------------------------------------------
# Who may set the command, and what is refused before a model call
# ---------------------------------------------------------------------------


def test_a_scenario_can_ask_for_a_check_but_never_set_the_command(folder):
    with pytest.raises(ValueError, match="needs a command, which only the person running generation can set"):
        _run([], folder, None)
    with pytest.raises(ValueError, match="only answers lines, readable"):
        _run([], folder, _checker(folder, checks=("lines", "readable")))
    for command in (["python", "evil.py"], "python evil.py", {"argv": ["python"]}, False):
        with pytest.raises(ValueError, match="command must be true"):
            checks_of({"final_judge": {"checks": [{**TOTAL, "command": command}]}})
    with pytest.raises(ValueError, match="either assertion or command"):
        checks_of({"final_judge": {"checks": [{**TOTAL, **SAYS_BED}]}})
    for place in ({"answer_checker": {}}, {"final_judge": {"answer_checker": {}}}, {"environment": {"answer_checker": {}}}):
        with pytest.raises(ValueError, match="person running generation|is not read"):
            checks_of(place)


@pytest.mark.parametrize(
    ("raw", "message"),
    [
        ([], "must be a mapping"),
        ({"checks": ["total"]}, "argv must be a non-empty list"),
        ({"argv": "python x.py", "checks": ["total"]}, "not a shell string"),
        ({"argv": ["python"]}, "checks must be a list of names"),
        ({"argv": ["python"], "checks": []}, "must list the ids"),
        ({"argv": ["python"], "checks": ["a", "a"]}, "each once"),
        ({"argv": ["python"], "checks": ["a"], "send_episode_id": True}, "send_episode_id is not a recognised key"),
        ({"argv": ["python"], "checks": ["a"], "timeout_seconds": 0}, "answer_checker.timeout_seconds must be a positive"),
    ],
)
def test_the_settings_are_checked(raw, message):
    with pytest.raises(ExternalExecutorConfigError, match=message):
        AnswerChecker.from_mapping(raw)


def test_a_settings_file_needs_its_own_block(tmp_path):
    path = tmp_path / "checker.yaml"
    path.write_text("external_tool_executor: {argv: [python]}\n", encoding="utf-8")
    with pytest.raises(ExternalExecutorConfigError, match="top-level 'answer_checker' mapping"):
        AnswerChecker.load(path)
    with pytest.raises(ExternalExecutorConfigError, match="cannot read"):
        AnswerChecker.load(tmp_path / "nope.yaml")


def test_a_command_that_can_not_answer_stops_the_run_before_it_starts(folder):
    _checker(folder).try_out()
    assert _requests(folder) == [
        {"protocol": "synaptic-answer-check/v1", "scenario": "", "episode_id": None, "checks": [], "conversation": []}
    ]
    with pytest.raises(ExternalToolExecutorError, match="answer checker exited with code"):
        AnswerChecker.from_mapping({"argv": [sys.executable, str(folder / "typo.py")], "checks": ["total"]}).try_out()
    with pytest.raises(ExternalToolExecutorError, match="answer checker could not start"):
        AnswerChecker.from_mapping({"argv": [str(folder / "no_program")], "checks": ["total"]}).try_out()


def _cli(folder, monkeypatch, replies, *, body=CHECKER, workers=1, tries=1, examples=1):
    """A whole ``generate`` run with the flag. Returns the rows it wrote."""
    from SynthChat import run
    from shared.llm.providers.lmstudio import LMStudioClient

    scenarios = folder / "scenarios"
    scenarios.mkdir()
    judged = {"checks": [TOTAL], "judge": {"rubric": "garden_reply", "max_retries": 1, "tries": tries}}
    (scenarios / "s.yaml").write_text(yaml.safe_dump({"scenarios": {"plain": {**PLAIN, "final_judge": judged}}}), encoding="utf-8")
    checker = _checker(folder, body)
    settings = {"argv": list(checker.command.argv), "checks": ["total"]}
    (folder / "checker.yaml").write_text(yaml.safe_dump({"answer_checker": settings}), encoding="utf-8")
    targets = folder / "targets.json"
    targets.write_text(json.dumps({"plain": examples}), encoding="utf-8")
    output = folder / "out.jsonl"
    with fake_openai_server(replies) as (port, _, pending):
        monkeypatch.setattr(run, "create_llm_client", lambda *_, **__: LMStudioClient(host="127.0.0.1", port=port, model="m"))
        monkeypatch.setattr(sys, "argv", [
            "run", "generate", "--scenarios-dir", str(scenarios), "--rubrics-dir", str(folder), "--output", str(output),
            "--targets-file", str(targets), "--workers", str(workers), "--answer-checker-config", str(folder / "checker.yaml"),
        ])
        run.main()
    assert pending == []
    return [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines() if '"conversations"' in line]


@pytest.mark.parametrize("number_of_workers", [1, 2])
def test_the_flag_reaches_the_run_and_its_workers(folder, monkeypatch, number_of_workers):
    [row] = _cli(folder, monkeypatch, ["When?", "At 07:00.", _verdict(1.0)], workers=number_of_workers)
    assert _checks(row) == [{"id": "total", "name": TOTAL["name"], "result": "pass", "detail": None}]
    assert len(_requests(folder)) == 2  # the request without checks, and the answer


# The command answers the request without checks, so the run starts, and then this to every answer.
_AFTER_THE_FIRST = 'import json, sys\nif not json.load(sys.stdin)["checks"]:\n    print(\'{"checks": {}}\')\n    sys.exit()\n'
ANSWER = ["Hm.", "At 09:00.", _verdict(1.0)]


def test_a_run_with_tries_saves_a_detail_with_half_a_character_and_goes_on(folder, monkeypatch):
    two_tries = [*ANSWER, *ANSWER[:2], _verdict(1.0, **CLEAN)]
    rows = _cli(folder, monkeypatch, two_tries * 2, body=_AFTER_THE_FIRST + HALF_EMOJI, tries=2, examples=2)
    assert len(rows) == 2 and not (folder / "out.jsonl.tries.ndjson").exists()
    for row in rows:
        assert [attempt["verdict"] for attempt in row["metadata"]["tries"]["attempts"]] == ["failed", "failed"]
        assert _checks(row)[0]["detail"] == "cut here \ufffd"


@pytest.mark.parametrize("tries", [1, 2])
def test_a_run_goes_on_after_a_reply_that_is_nested_too_deeply(folder, monkeypatch, tries):
    rows = _cli(folder, monkeypatch, [*ANSWER, *ANSWER], body=_AFTER_THE_FIRST + "print('[' * 200000)", tries=tries, examples=2)
    assert [(check["result"], check["detail"]) for row in rows for check in _checks(row)] == [
        ("error", "answer checker returned malformed output: stdout is nested too deeply")
    ] * 2


# ---------------------------------------------------------------------------
# The example in the docs
# ---------------------------------------------------------------------------

DOCS = ROOT / ".skills" / "synthetic-data-generation" / "references" / "scenario-authoring.md"


def test_the_docs_example_is_what_the_example_command_gets_and_returns(monkeypatch):
    monkeypatch.chdir(ROOT)
    section = DOCS.read_text(encoding="utf-8").split("### Checks by your own command")[1].split("\n### ")[0]
    asked, answered = (json.loads(block) for block in re.findall(r"```json\n(.*?)```", section, re.S))
    scenario, _ = (yaml.safe_load(block) for block in re.findall(r"```yaml\n(.*?)```", section, re.S))
    assert [check["id"] for check in checks_of(scenario)] == asked["checks"]

    raw = yaml.safe_load((ROOT / "examples" / "answer_checker" / "checker.yaml").read_text(encoding="utf-8"))["answer_checker"]
    checker = AnswerChecker.from_mapping({**raw, "argv": [sys.executable, raw["argv"][1]]})
    checker.try_out()

    def ask(reply, checks=("readable", "total")):
        conversation = [*asked["conversation"][:-1], {"role": "assistant", "content": reply}]
        return checker.run(checks, scenario="invoice", episode_id=None, conversation=conversation)

    [[check, result]] = answered["checks"].items()
    assert ask(asked["conversation"][-1]["content"], asked["checks"]) == {check: (result["result"], result["detail"])}
    good = {"lines": [{"item": "Tape", "quantity": 3, "price": 0.1}, {"item": "Brush", "quantity": 1, "price": 4}], "total": 4.3}
    assert ask(json.dumps(good)) == {"readable": ("pass", None), "total": ("pass", None)}
    for unreadable in ("Here you go!", "[]", '{"lines": [], "total": "4"}'):
        assert [result for result, _ in ask(unreadable).values()] == ["fail", "error"]
