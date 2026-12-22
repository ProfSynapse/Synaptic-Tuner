"""A failed answer is done again from the start, with private guidance or without.

The generating model and the judge are one fake server; no model runs.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import textwrap
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tests" / "synthchat"))

from test_judge_rubrics import ANSWER, _episode, _reply  # noqa: E402
from test_tool_list_reasoning import NATIVE_REPLIES, USER  # noqa: E402
from test_tool_loading_generation import fake_openai_server  # noqa: E402

from SynthChat.generator import ScenarioLoader, SynthChatGenerator  # noqa: E402
from SynthChat.tries import DEFAULT_GUIDANCE_TEMPLATE, guidance_points, try_settings  # noqa: E402
from SynthChat.tries_file import TriesFile, drop_torn_line  # noqa: E402
from shared.environments import EnvironmentValidator  # noqa: E402
from shared.environments.external_executor import ExternalToolExecutor, ExternalToolExecutorConfig  # noqa: E402
from shared.judge import RubricLoader  # noqa: E402
from shared.llm.exceptions import LLMResponseError  # noqa: E402
from shared.llm.providers.lmstudio import LMStudioClient  # noqa: E402
from shared.rubric_judge import GUIDANCE_INSTRUCTIONS  # noqa: E402

SCENARIOS = ROOT / "SynthChat" / "scenarios"
NATIVE_SCENARIO = "tool_loading_garden_watering_native"
RUBRIC = {
    "name": "Garden Reply",
    "description": "Whether the reply is right.",
    "scope": "response",
    "pass_threshold": 0.75,
    "guidance": True,
    "dimensions": [
        {"key": "grounded", "name": "Says only what the tools showed", "weight": 0.5},
        {"key": "complete", "name": "Covers everything asked", "description": "The bed, the time and the length.", "weight": 0.5},
    ],
    "judge_prompt": "Check this.\n{transcript}\n\nItems:\n{dimensions}",
}
GUIDANCE = "Say which bed, when and for how long."


def _verdict(complete, guidance=""):
    return json.dumps({
        "grounded": {"reasoning": "It is.", "score": 1.0, "guidance": ""},
        "complete": {"reasoning": "It left out the length, which should be 10 minutes.", "score": complete, "guidance": guidance},
    })


def _generator(port, rubrics_dir, output, validator=None):
    return SynthChatGenerator(
        config_dir=ROOT / "SynthChat" / "config",
        scenarios_dir=SCENARIOS,
        rubrics_dir=rubrics_dir,
        llm_client=LMStudioClient(host="127.0.0.1", port=port, model="local-test-model"),
        engine=None,
        environment_validator=validator or EnvironmentValidator(backend="local"),
        enable_stage_validation=False,
        tries_file=None if output is None else TriesFile(output),
    )


def _generate(replies, rubrics_dir, *, judge, scenario_key=NATIVE_SCENARIO, output=None, validator=None):
    folder = tempfile.TemporaryDirectory()
    output = output or Path(folder.name) / "run.jsonl"
    scenario = ScenarioLoader(SCENARIOS).get_scenario(scenario_key)
    scenario = {**scenario, "final_judge": {"judge": {"max_retries": 1, **judge}}}
    with fake_openai_server(replies) as (port, requests_seen, pending):
        result = _generator(port, rubrics_dir, output, validator).generate_single(
            scenario_key=scenario_key, scenario=scenario, max_iterations=1, randomize_params=False
        )
    assert pending == []
    return result, [request["body"] for request in requests_seen]


@pytest.fixture
def rubrics(tmp_path):
    (tmp_path / "garden_reply.yaml").write_text(yaml.safe_dump(RUBRIC), encoding="utf-8")
    return tmp_path


BAD_REPLIES = [*NATIVE_REPLIES[:2], {"content": "Done.", "reasoning_content": "short"}]


def test_a_native_retry_starts_fresh_with_guidance_only_the_model_sees(rubrics):
    result, requests = _generate(
        [USER, *BAD_REPLIES, _verdict(0.2, GUIDANCE), *NATIVE_REPLIES, _verdict(1.0)],
        rubrics, judge={"rubric": "garden_reply", "tries": 2},
    )
    assert result.success, result.stage_failures
    first, second = requests[1:4], requests[5:8]
    sent = DEFAULT_GUIDANCE_TEMPLATE.replace("{points}", f"- {GUIDANCE}")
    for before, after in zip(first, second):
        # One system message, at the start: the same text, then the guidance.
        assert [message["role"] for message in after["messages"]] == [message["role"] for message in before["messages"]]
        assert after["messages"][0]["content"] == f"{before['messages'][0]['content']}\n\n{sent}"
        assert after["tools"] == before["tools"]
    # The first request is the original conversation: the person's message is last.
    assert second[0]["messages"][1:] == first[0]["messages"][1:] == [{"role": "user", "content": USER}]
    # The new try is judged on the conversation and tools, not on the guidance.
    judged = json.dumps(requests[8]["messages"])
    assert GUIDANCE not in judged and "take care of the following" not in judged

    saved = result.example["metadata"].pop("tries")
    assert GUIDANCE not in json.dumps(result.example)
    assert "Done." != result.example["conversations"][-1]["content"]
    one, two = saved["attempts"]
    assert (one["verdict"], two["verdict"], saved["verdict"]) == ("failed", "passed", "passed")
    assert one["previous_id"] is None and one["guidance"] is None
    assert two["previous_id"] == saved["previous_id"] == one["id"] != two["id"] == saved["id"]
    assert two["guidance"] == sent
    assert two["guidance_points"] == [{"key": "complete", "source": "judge", "text": GUIDANCE}]
    assert one["example"]["conversations"][-1]["content"] == "Done." and one["stage_failures"] == ["final"]
    assert one["example"]["metadata"]["stage_reviews"]["final"]["judge"]["per_dimension"][1]["guidance"] == GUIDANCE
    assert "example" not in two


def test_a_structured_retry_gets_guidance_with_its_instructions():
    judge = {"rubric": "helpdesk_answer", "tries": 2}
    call = _episode()[1]
    answers = [call, json.dumps({"content": "Maybe.", "tool_calls": None}), json.dumps(_reply(complete=0.0)),
               call, json.dumps({"content": ANSWER, "tool_calls": None}), json.dumps(_reply())]
    result, requests = _generate(
        [_episode()[0], *answers], ROOT / "SynthChat" / "rubrics", judge=judge, scenario_key="library_helpdesk_rubric_judge"
    )
    assert result.success, result.stage_failures
    # This rubric asks for no guidance, so its own text for the failed item is used.
    sent = DEFAULT_GUIDANCE_TEMPLATE.replace("{points}", "- Answers everything asked")
    assert result.example["metadata"]["tries"]["attempts"][1]["guidance"] == sent
    prompts = [json.dumps(request["messages"], ensure_ascii=False) for request in requests]
    assert [json.dumps(sent, ensure_ascii=False)[1:-1] in prompt for prompt in prompts] == [False] * 4 + [True] * 2 + [False]
    assert "why complete" not in prompts[4] and "Maybe." not in prompts[4]


def test_a_plain_rerun_sends_exactly_the_first_requests_again(rubrics):
    result, requests = _generate(
        [USER, *NATIVE_REPLIES, _verdict(0.2, GUIDANCE), *NATIVE_REPLIES, _verdict(1.0)],
        rubrics, judge={"rubric": "garden_reply", "tries": 2, "feedback": False},
    )
    assert requests[5:8] == requests[1:4]
    attempt = result.example["metadata"]["tries"]["attempts"][1]
    assert attempt["guidance"] is None and attempt["guidance_points"] == []


def test_the_last_try_stays_failed_when_the_tries_run_out(rubrics):
    result, _ = _generate(
        [USER, *BAD_REPLIES, _verdict(0.2, GUIDANCE), *BAD_REPLIES, _verdict(0.4), *BAD_REPLIES, _verdict(0.3)],
        rubrics, judge={"rubric": "garden_reply", "tries": 3},
    )
    assert result.success is False and result.stage_failures == ["final"]
    attempts = result.example["metadata"]["tries"]["attempts"]
    assert [(attempt["number"], attempt["verdict"]) for attempt in attempts] == [(1, "failed"), (2, "failed"), (3, "failed")]
    assert [attempt["previous_id"] for attempt in attempts] == [None, attempts[0]["id"], attempts[1]["id"]]
    assert result.example["metadata"]["stage_reviews"]["final"]["judge"]["score"] == pytest.approx(0.65)


def test_a_judge_without_a_verdict_is_not_a_reason_to_try_again(rubrics):
    result, _ = _generate([USER, *NATIVE_REPLIES, "no idea"], rubrics, judge={"rubric": "garden_reply", "tries": 2})
    assert result.example["metadata"]["tries"]["verdict"] == "unjudged"
    assert result.success is False and len(result.example["metadata"]["tries"]["attempts"]) == 1


def test_a_pass_stops_and_one_try_leaves_the_row_as_it_was(rubrics):
    passed, _ = _generate([USER, *NATIVE_REPLIES, _verdict(1.0)], rubrics, judge={"rubric": "garden_reply", "tries": 3})
    assert len(passed.example["metadata"]["tries"]["attempts"]) == 1
    once, _ = _generate([USER, *BAD_REPLIES, _verdict(0.2)], rubrics, judge={"rubric": "garden_reply"})
    assert "tries" not in once.example["metadata"] and once.success is False


# ---------------------------------------------------------------------------
# What guidance may say
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "written,source",
    [
        ("Make sure the total covers every item on the list.", "judge"),
        ("Water for the length the message asks for, 10 minutes.", "judge"),  # 10 is in the request
        ("The total should be 57.", "rubric"),  # a result to work out
        ("Open garden-notes.md first.", "rubric"),  # a fact not shown yet
        ('Say that the bed is "North corner".', "rubric"),
        ("", "rubric"),
        (None, "rubric"),
    ],
)
def test_guidance_that_hands_over_an_answer_falls_back_to_the_rubric(written, source):
    rubric = RubricLoader.parse("garden_reply", yaml.safe_dump(RUBRIC).encode("utf-8"))
    item = {"key": "complete", "score": 0.2, "reasoning": "The total should be 57."}
    judge = {
        "pass_threshold": 0.75, "failed_floors": ["grounded"],
        "per_dimension": [{"key": "grounded", "score": 0.8, "reasoning": "r"}, item if written is None else {**item, "guidance": written}],
    }
    floor, point = guidance_points(judge, rubric, ["Water bed-2 for 10 minutes."])
    assert floor == {"key": "grounded", "source": "rubric", "text": "Says only what the tools showed"}
    assert point["source"] == source
    assert point["text"] == (written if source == "judge" else "Covers everything asked: The bed, the time and the length.")
    assert ("refused_guidance" in point) == bool(written and source == "rubric")


def test_the_judge_is_told_how_to_write_guidance_and_the_text_is_traceable(rubrics):
    result, requests = _generate([USER, *NATIVE_REPLIES, _verdict(1.0)], rubrics, judge={"rubric": "garden_reply"})
    sent = requests[-1]
    assert sent["messages"][-1]["content"].endswith(GUIDANCE_INSTRUCTIONS)
    assert "- complete: Covers everything asked: The bed, the time and the length." in sent["messages"][-1]["content"]
    entry = sent["response_format"]["json_schema"]["schema"]["properties"]["complete"]
    assert entry["required"] == ["reasoning", "score", "guidance"]
    assert len(result.example["metadata"]["stage_reviews"]["final"]["judge"]["rubric"]["guidance_instructions_sha256"]) == 64


# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "scenario,error",
    [
        ({"final_judge": {"judge": {"rubric": "r", "tries": 0}}}, "tries must be a whole number, 1 or more"),
        ({"final_judge": {"judge": {"rubric": "r", "tries": True}}}, "tries must be a whole number"),
        ({"final_judge": {"judge": {"rubric": "r", "feedback": "failed"}}}, "feedback must be true or false"),
        ({"final_judge": {"judge": {"rubric": "r", "guidance_template": "Take care."}}}, r"must use \{points\}"),
        ({"final_judge": {"judge": {"rubric": "r", "guidance_template": "{points} {reasoning}"}}}, "no other placeholder"),
        ({"final_judge": {"judge": {"prompt": "p", "tries": 2}}}, "tries needs a rubric"),
        ({"judge": {"in_loop": {"rubric": "r", "tries": 2}}}, "judge.in_loop.tries is not read"),
        ({"user_generation": {"judge": {"feedback": True}}}, "user_generation.judge.feedback is not read"),
    ],
)
def test_bad_or_misplaced_settings_are_named(scenario, error):
    with pytest.raises(ValueError, match=error):
        try_settings(scenario)


def test_the_example_scenario_allows_two_tries():
    scenario = ScenarioLoader(SCENARIOS).get_scenario("library_helpdesk_two_tries")
    assert (try_settings(scenario).total, try_settings(scenario).feedback) == (2, True)
    assert try_settings({}).total == 1


# ---------------------------------------------------------------------------
# Finished tries survive whatever stops the next one
# ---------------------------------------------------------------------------


GUIDED = {"rubric": "garden_reply", "tries": 3}
FIRST_TRY = [USER, *BAD_REPLIES, _verdict(0.2, GUIDANCE)]
SENT = DEFAULT_GUIDANCE_TEMPLATE.replace("{points}", f"- {GUIDANCE}")


def _without_ids(example):
    """An example without what differs between any two runs."""
    text = json.loads(json.dumps(example))
    ids = {attempt["id"]: f"try-{attempt['number']}" for attempt in text["metadata"]["tries"]["attempts"]}

    def clean(value):
        if isinstance(value, dict):
            return {k: clean(v) for k, v in value.items() if k not in {"generated_at", "latency_s", "root", "episode_id"}}
        if isinstance(value, list):
            return [clean(item) for item in value]
        return ids.get(value, value) if isinstance(value, str) else value

    return clean(text)


def test_an_error_in_a_retry_leaves_the_finished_try_on_disk_and_resume_goes_on(rubrics, tmp_path):
    output = tmp_path / "run.jsonl"
    # The server fails in the middle of the second try.
    with pytest.raises(LLMResponseError):
        _generate([*FIRST_TRY, NATIVE_REPLIES[0]], rubrics, judge=GUIDED, output=output)
    assert not output.exists()  # no row, so nothing to mistake for a pass
    saved = TriesFile(output).interrupted()
    assert [(a["number"], a["verdict"], a["example"]["conversations"][-1]["content"]) for a in saved[0].attempts] == [
        (1, "failed", "Done.")
    ]
    assert saved[0].next_guidance == SENT and saved[0].finished is False

    with fake_openai_server([*NATIVE_REPLIES, _verdict(1.0)]) as (port, requests_seen, pending):
        resumed = _generator(port, rubrics, output).continue_tries(saved[0])
    assert pending == [] and resumed.success is True
    # Only the second try ran, from the original request, with the same guidance.
    first = requests_seen[0]["body"]["messages"]
    assert [message["role"] for message in first] == ["system", "user"]
    assert first[0]["content"].endswith(SENT) and first[1]["content"] == USER
    whole, _ = _generate([*FIRST_TRY, *NATIVE_REPLIES, _verdict(1.0)], rubrics, judge=GUIDED)
    assert _without_ids(resumed.example) == _without_ids(whole.example)
    assert resumed.example["metadata"]["tries"]["attempts"][0]["id"] == saved[0].attempts[0]["id"]


KILLED = """
    import os, sys
    from pathlib import Path
    sys.path[:0] = [{root!r}, {tests!r}]
    import test_judge_tries as tests
    from shared.llm.providers.lmstudio import LMStudioClient

    ask = LMStudioClient.native_tool_chat
    calls = []

    def ask_or_die(self, **kwargs):
        calls.append(1)
        if len(calls) == {die_at}:
            os._exit(9)  # no cleanup of any kind, like a killed process
        return ask(self, **kwargs)

    LMStudioClient.native_tool_chat = ask_or_die
    tests._generate({replies!r}, Path({rubrics!r}), judge=tests.GUIDED, output=Path({output!r}))
"""


def test_a_killed_process_loses_no_finished_try(rubrics, tmp_path):
    output = tmp_path / "run.jsonl"
    script = tmp_path / "killed.py"
    script.write_text(
        textwrap.dedent(KILLED).format(
            root=str(ROOT), tests=str(ROOT / "tests" / "synthchat"), rubrics=str(rubrics), output=str(output),
            die_at=len(BAD_REPLIES) + 2, replies=[*FIRST_TRY, *NATIVE_REPLIES, _verdict(1.0)],
        ),
        encoding="utf-8",
    )
    done = subprocess.run([sys.executable, str(script)], cwd=ROOT, capture_output=True, text=True, timeout=60, env=dict(os.environ))
    assert done.returncode == 9, done.stderr
    saved = TriesFile(output).interrupted()
    assert [attempt["verdict"] for attempt in saved[0].attempts] == ["failed"] and saved[0].next_guidance == SENT
    assert not output.exists()


def _cli(monkeypatch, output, rubrics_dir, targets, *flags, port=0):
    from SynthChat import run

    monkeypatch.setattr(run, "create_llm_client", lambda *_, **__: LMStudioClient(host="127.0.0.1", port=port, model="m"))
    argv = ["synthchat", "generate", "--output", str(output), "--rubrics-dir", str(rubrics_dir), "--env-backend", "local"]
    argv += ["--config-dir", str(ROOT / "SynthChat" / "config"), "--scenarios-dir", str(output.parent / "scenarios")]
    argv += ["--targets-file", str(targets), "--max-iterations", "1", *flags]
    monkeypatch.setattr(sys, "argv", argv)
    run.main()


@pytest.fixture
def cli_files(rubrics, tmp_path):
    scenario = ScenarioLoader(SCENARIOS).get_scenario(NATIVE_SCENARIO)
    scenario = {**scenario, "final_judge": {"judge": {"max_retries": 1, **GUIDED}}}
    (tmp_path / "scenarios").mkdir()
    (tmp_path / "scenarios" / "one.yaml").write_text(yaml.safe_dump({"scenarios": {"garden": scenario}}), encoding="utf-8")
    (tmp_path / "targets.json").write_text('{"garden": 1}', encoding="utf-8")
    return tmp_path / "run.jsonl", rubrics, tmp_path / "targets.json"


@pytest.mark.parametrize("workers", [[], ["--workers", "2"]])
def test_the_command_says_what_was_interrupted_and_resumes_it(cli_files, monkeypatch, capsys, workers):
    output, rubrics_dir, targets = cli_files
    tries = TriesFile(output)
    with fake_openai_server(FIRST_TRY) as (port, _, _pending):
        if workers:
            _cli(monkeypatch, output, rubrics_dir, targets, *workers, port=port)
        else:
            with pytest.raises(LLMResponseError):
                _cli(monkeypatch, output, rubrics_dir, targets, port=port)
    assert "1 example(s) stopped before their last try" in capsys.readouterr().out
    assert output.read_text(encoding="utf-8") == "" and tries.path.exists()
    # A row and a record that were only half written when the process died.
    with output.open("ab") as handle:
        handle.write(b'{"conversations": [')
    with tries.path.open("ab") as handle:
        handle.write(b'{"record": "try", "epis')

    with fake_openai_server([*NATIVE_REPLIES, _verdict(1.0)]) as (port, _, pending):
        _cli(monkeypatch, output, rubrics_dir, targets, "--resume-tries", port=port)
    assert pending == []
    (row,) = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
    assert [attempt["verdict"] for attempt in row["metadata"]["tries"]["attempts"]] == ["failed", "passed"]
    assert not tries.path.exists()  # everything in it is in the row


def test_a_finished_example_whose_row_was_never_written_is_not_generated_again(rubrics, tmp_path):
    output = tmp_path / "run.jsonl"
    result, _ = _generate([USER, *NATIVE_REPLIES, _verdict(1.0)], rubrics, judge=GUIDED, output=output)
    (saved,) = TriesFile(output).interrupted()
    assert saved.finished is True
    again = _generator(1, rubrics, output).continue_tries(saved)  # nothing listens on this port
    assert again.example == json.loads(json.dumps(result.example)) and again.success is True


def test_resuming_with_a_changed_rubric_is_refused(rubrics, tmp_path):
    output = tmp_path / "run.jsonl"
    with pytest.raises(LLMResponseError):
        _generate(FIRST_TRY, rubrics, judge=GUIDED, output=output)
    (rubrics / "garden_reply.yaml").write_text(yaml.safe_dump({**RUBRIC, "pass_threshold": 0.1}), encoding="utf-8")
    with pytest.raises(ValueError, match="rubric 'garden_reply' changed since this episode started"):
        _generator(1, rubrics, output).continue_tries(TriesFile(output).interrupted()[0])


def test_more_than_one_try_needs_somewhere_to_save_them(rubrics):
    scenario = ScenarioLoader(SCENARIOS).get_scenario("library_helpdesk_two_tries")
    with pytest.raises(ValueError, match="needs a file to save finished tries in"):
        _generator(1, ROOT / "SynthChat" / "rubrics", None).generate_single(
            scenario_key="k", scenario=scenario, max_iterations=1, randomize_params=False
        )


def test_line_separators_inside_a_reply_do_not_split_its_record(tmp_path):
    tries = TriesFile(tmp_path / "run.jsonl")
    text = "one\u2028two\x85three\nfour"
    tries.write_job("e", {"text": text})
    tries.write_try("e", {"id": "t", "text": text}, finished=False, next_guidance=text)
    (saved,) = tries.interrupted()
    assert (saved.job["text"], saved.attempts[0]["text"], saved.next_guidance) == (text, text, text)


def test_only_a_partly_written_last_line_is_cut_off(tmp_path):
    path = tmp_path / "f"
    for before, after in [(b"", b""), (b"a\nb\n", b"a\nb\n"), (b"a\nb", b"a\n"), (b"b" * 70000, b""), (b"a\n" + b"b" * 70000, b"a\n")]:
        path.write_bytes(before)
        drop_torn_line(path)
        assert path.read_bytes() == after


# ---------------------------------------------------------------------------
# A clean world for every try
# ---------------------------------------------------------------------------


def _external(**config):
    argv = [sys.executable, str(ROOT / "examples" / "tool_executor" / "garden_checker.py")]
    executor = ExternalToolExecutor(ExternalToolExecutorConfig.from_mapping({"argv": argv, "timeout_seconds": 20, **config}))
    return EnvironmentValidator(backend="local", external_executor=executor)


def test_retries_with_an_external_command_need_episode_ids(rubrics):
    with pytest.raises(ValueError, match="Set send_episode_id: true in external_tool_executor"):
        _generate([], rubrics, judge=GUIDED, validator=_external())
    # One try, or a command that runs none of this scenario's tools, is no problem.
    _generate([USER, *NATIVE_REPLIES, _verdict(1.0)], rubrics, judge={"rubric": "garden_reply"}, validator=_external())
    _generate([USER, *NATIVE_REPLIES, _verdict(1.0)], rubrics, judge=GUIDED, validator=_external(tools=["other_tool"]))

    result, _ = _generate(
        [*FIRST_TRY, *NATIVE_REPLIES, _verdict(1.0)], rubrics, judge=GUIDED, validator=_external(send_episode_id=True)
    )
    first = result.example["metadata"]["tries"]["attempts"][0]["example"]["metadata"]["environment"]["episode_id"]
    assert first != result.example["metadata"]["environment"]["episode_id"]


def test_an_environment_a_model_writes_is_refused_too(rubrics):
    scenario = ScenarioLoader(SCENARIOS).get_scenario(NATIVE_SCENARIO)
    scenario = {**scenario, "environment_mode": "hybrid", "environment": {}, "final_judge": {"judge": dict(GUIDED)}}
    with pytest.raises(ValueError, match="may run this scenario's tools without an episode id"):
        _generator(1, rubrics, Path("unused.jsonl"), _external()).generate_single(
            scenario_key="k", scenario=scenario, max_iterations=1, randomize_params=False
        )
