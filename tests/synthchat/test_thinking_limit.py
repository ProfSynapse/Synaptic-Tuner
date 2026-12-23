"""``assistant_generation.thinking``: a thinking limit with a closing line, on llama-server only.

The server is a fake one on 127.0.0.1 that writes one token per word. No model runs.
"""

from __future__ import annotations

import json
import subprocess
import sys
import threading
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tests" / "synthchat"))

from test_judge_tries import CLEAN, RUBRIC, SCENARIOS, _verdict  # noqa: E402
from test_tool_list_reasoning import NATIVE_REPLIES, USER  # noqa: E402

from SynthChat.agentic.thinking import thinking_settings  # noqa: E402
from SynthChat.generator import ScenarioLoader, SynthChatGenerator  # noqa: E402
from SynthChat.scripts import project_rollout_datasets as proj  # noqa: E402
from SynthChat.tries_file import TriesFile  # noqa: E402
from shared.environments import EnvironmentValidator  # noqa: E402
from shared.llm.factory import create_client  # noqa: E402
from shared.llm.exceptions import LLMConnectionError, LLMResponseError  # noqa: E402
from shared.llm.providers.llama_server import LlamaServerClient  # noqa: E402
from shared.llm.providers.lmstudio import LMStudioClient  # noqa: E402

SCENARIO = "tool_loading_garden_watering_native"
CLOSING = "Enough thought, now the answer."
LIMITED = {"enabled": True, "limit_tokens": 20, "closing": CLOSING}
SENT = {
    "chat_template_kwargs": {"enable_thinking": True},
    "reasoning_budget_tokens": 20,
    "reasoning_budget_message": CLOSING,
}


@contextmanager
def llama_server(replies):
    seen, pending = [], list(replies)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            seen.append((self.path, body))
            if self.path == "/tokenize":
                answer = {"tokens": list(range(len(body["content"].split())))}
            else:
                reply = pending.pop(0)
                message = {"role": "assistant", **(reply if isinstance(reply, dict) else {"content": reply})}
                finish = "tool_calls" if message.get("tool_calls") else "stop"
                answer = {"choices": [{"message": message, "finish_reason": finish}]}
            data = json.dumps(answer).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server.server_address[1], seen, pending
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


@pytest.fixture
def rubrics(tmp_path):
    (tmp_path / "garden_reply.yaml").write_text(yaml.safe_dump(RUBRIC), encoding="utf-8")
    return tmp_path


def _scenario(thinking, resend_reasoning=False, **changes):
    scenario = ScenarioLoader(SCENARIOS).get_scenario(SCENARIO)
    generation = {**scenario["assistant_generation"], **({} if thinking is None else {"thinking": thinking})}
    if resend_reasoning:
        generation["resend_reasoning"] = True
    return {**scenario, "assistant_generation": generation, **changes}


def _generator(client, rubrics_dir, tries_file=None):
    return SynthChatGenerator(
        config_dir=ROOT / "SynthChat" / "config", scenarios_dir=SCENARIOS, rubrics_dir=rubrics_dir, llm_client=client, engine=None,
        environment_validator=EnvironmentValidator(backend="local"), enable_stage_validation=False, tries_file=tries_file,
    )


def _run(replies, rubrics_dir, thinking=LIMITED, tries_file=None, **changes):
    with llama_server(replies) as (port, seen, pending):
        client = LlamaServerClient(host="127.0.0.1", port=port, model="local-test-model")
        result = _generator(client, rubrics_dir, tries_file).generate_single(
            scenario_key=SCENARIO, scenario=_scenario(thinking, **changes), max_iterations=1, randomize_params=False
        )
        assert pending == []
    return result, [body for path, body in seen if path != "/tokenize"], [body for path, body in seen if path == "/tokenize"]


def _thinks(*thoughts):
    return [{**reply, "reasoning_content": thought} for reply, thought in zip(NATIVE_REPLIES, thoughts)]


def _summary(result):
    return result.example["metadata"]["environment"]["native_teacher"].get("thinking")


CUT = f"The user wants bed-2 watered and I keep on thinking about it\n\n{CLOSING}"


def test_the_limit_goes_with_every_request_for_an_answer_and_with_no_other(rubrics):
    final = {"judge": {"rubric": "garden_reply", "max_retries": 1}}
    result, requests, _ = _run([USER, *_thinks("Load it.", CUT, "Say it."), _verdict(1.0)], rubrics, final_judge=final)
    assert result.success, result.stage_failures
    user, *steps, judge = requests
    assert len(steps) == 3 and all({key: step[key] for key in SENT} == SENT for step in steps)
    assert not set(SENT) & (set(user) | set(judge))

    # Saved as the server sent it, with a mark on each step.
    raw = [turn["raw"] for turn in result.example["conversation_trace"] if turn["kind"] == "assistant_response"]
    assert [step["reasoning_content"] for step in raw] == ["Load it.", CUT, "Say it."]
    assert [step["thinking_ended_by_limit"] for step in raw] == [False, True, False]
    assert _summary(result) == {**LIMITED, "steps_ended_by_limit": 1, "steps_over_limit": 0, "problems": []}


def test_without_the_block_the_same_requests_go_out_as_before(rubrics):
    result, requests, _ = _run([USER, *NATIVE_REPLIES], rubrics, thinking=None)
    assert result.success and not any(set(SENT) & set(request) for request in requests)
    assert _summary(result) is None and "thinking_ended_by_limit" not in json.dumps(result.example)


@pytest.mark.parametrize("enabled", [True, False])
def test_thinking_can_be_switched_without_a_limit(rubrics, enabled):
    thoughts = ("word " * 500, "", "") if enabled else ("", "", "")
    result, requests, counted = _run([USER, *_thinks(*thoughts)], rubrics, thinking={"enabled": enabled})
    assert result.success and counted == [] and _summary(result) == {"enabled": enabled}
    for step in requests[1:]:
        assert step["chat_template_kwargs"] == {"enable_thinking": enabled} and "reasoning_budget_tokens" not in step
    assert "thinking_ended_by_limit" not in json.dumps(result.example)


THOUGHT_ANYWAY = [
    {**NATIVE_REPLIES[0], "reasoning_content": "THOUGHT a"},
    {**NATIVE_REPLIES[0], "content": "<think>THOUGHT a</think>", "reasoning_content": ""},
]


@pytest.mark.parametrize("reply", THOUGHT_ANYWAY, ids=["kept apart", "in the reply"])
def test_thinking_that_was_switched_off_fails_the_answer_and_is_not_exported(rubrics, tmp_path, monkeypatch, capsys, reply):
    result, _, _ = _run([USER, reply], rubrics, thinking={"enabled": False})
    assert "native_thinking_settings_ignored" in result.stage_failures and result.success is False
    assert _summary(result) == {"enabled": False, "problems": ["thinking is switched off and the reply has thinking"]}
    _, rows = _export(tmp_path, monkeypatch, capsys, result, "--sft-projection", "per_turn")
    assert "THOUGHT" not in json.dumps([rows[name] for name in ("sft", "kto", "grpo", "dpo")])


def _steps(result):
    raw = [turn["raw"] for turn in result.example["conversation_trace"] if turn["kind"] == "assistant_response"]
    return [(step["thinking_ended_by_limit"], step.get("thinking_over_limit", False)) for step in raw]


FINE, ENDED, OVER, ENDED_AND_OVER = (False, False), (True, False), (False, True), (True, True)
ALL_FLAGS = (("--sft-projection", "per_turn"), ("--sft-projection", "per_turn", "--grpo-projection", "tool_turns"), ("--include-failed-tries",), ())


@pytest.mark.parametrize(
    ("limit", "thought", "step"),
    [
        (20, "word " * 20 + "TOOLONG", OVER),  # one token more
        (100, "word " * 160, OVER),  # also two fair thoughts of 80 that a server joined: nobody can tell
        # What a server leaves that stops writing the closing line at a tag it takes for the end of the thought.
        (20, "word " * 20 + "Enough thought,", OVER),
        # The model wrote the closing line itself and went on.
        (20, f"{CLOSING} " + "word " * 21, ENDED_AND_OVER),
        (20, "word " * 60 + CLOSING, ENDED_AND_OVER),
    ],
    ids=["one token over", "several thoughts in one reply", "half a closing line", "closing line quoted early", "closing line quoted late"],
)
def test_thinking_longer_than_the_limit_fails_the_answer_and_is_not_exported(rubrics, tmp_path, monkeypatch, capsys, limit, thought, step):
    settings = {**LIMITED, "limit_tokens": limit}
    result, requests, _ = _run([USER, *_thinks("Load it.", "Set it.", thought)], rubrics, thinking=settings)
    assert result.success is False and result.stage_failures == ["native_thinking_over_limit"]
    # Found at the end: the answer was finished, and its environment passed.
    assert len(requests) == 4 and result.example["metadata"]["environment"]["passed"] is True
    assert _steps(result) == [FINE, FINE, step]
    assert _summary(result) == {**settings, "steps_ended_by_limit": int(step[0]), "steps_over_limit": 1, "problems": []}
    # No KTO positive, and no negative either: the answer itself was right.
    assert result.example["metadata"]["labels"]["filter"]["kto_candidate_label"] is None
    for flags in ALL_FLAGS:
        _, rows = _export(tmp_path, monkeypatch, capsys, result, *flags)
        assert rows["sft"] == rows["kto"] == rows["grpo"] == rows["dpo"] == [], flags


@pytest.mark.parametrize(
    ("thought", "step", "counted"),
    [
        ("word " * 20, FINE, 1),  # exactly the limit
        ("Short thought.", FINE, 0),  # fewer bytes than tokens allowed: not even counted
        # The server cut it at the limit. Counted again, that text can take a few more tokens.
        ("word " * 20 + CLOSING, ENDED, 1),
        ("word " * 28 + CLOSING, ENDED, 1),
        # A second thought after the one that the limit ended.
        (f"{CUT} One more thing. Fine.", ENDED, 2),
    ],
    ids=["at the limit", "short", "ended by the limit", "ended, counted a few tokens higher", "ended, then a second thought"],
)
def test_thinking_within_the_limit_or_ended_by_it_is_a_pass(rubrics, tmp_path, monkeypatch, capsys, thought, step, counted):
    result, _, requests = _run([USER, *_thinks("Load it.", thought, "Say it.")], rubrics)
    assert result.success, result.stage_failures
    assert _steps(result) == [FINE, step, FINE] and len(requests) == counted
    assert _summary(result) == {**LIMITED, "steps_ended_by_limit": int(step[0]), "steps_over_limit": 0, "problems": []}
    assert "thinking_over_limit" not in json.dumps(result.example["conversation_trace"])
    # Only the step that the limit ended is no training target.
    _, rows = _export(tmp_path, monkeypatch, capsys, result, "--sft-projection", "per_turn")
    assert [row["metadata"]["turn_index"] for row in rows["sft"]] == ([1, 3] if step is ENDED else [1, 2, 3])
    assert CLOSING not in json.dumps(rows["sft"])


def test_the_token_count_names_the_model(rubrics):
    _, _, counted = _run([USER, *_thinks("Load it.", "word " * 20, "Say it.")], rubrics)
    assert counted == [{"model": "local-test-model", "content": ("word " * 20).strip(), "add_special": False}]


def _whole_run(tmp_path, monkeypatch, capsys, replies, examples):
    """``generate`` and then the export, as a person runs them. Returns what was printed and the exported rows."""
    from SynthChat import run

    (tmp_path / "garden_reply.yaml").write_text(yaml.safe_dump(RUBRIC), encoding="utf-8")
    (tmp_path / "scenarios").mkdir()
    (tmp_path / "scenarios" / "one.yaml").write_text(yaml.safe_dump({"scenarios": {"garden": _scenario(LIMITED)}}), encoding="utf-8")
    (tmp_path / "targets.json").write_text(json.dumps({"garden": examples}), encoding="utf-8")
    output = tmp_path / "run.jsonl"
    with llama_server(replies) as (port, _, pending):
        client = LlamaServerClient(host="127.0.0.1", port=port, model="local-test-model")
        monkeypatch.setattr(run, "create_llm_client", lambda *_, **__: client)
        argv = ["synthchat", "generate", "--output", str(output), "--rubrics-dir", str(tmp_path), "--env-backend", "local"]
        argv += ["--config-dir", str(ROOT / "SynthChat" / "config"), "--scenarios-dir", str(tmp_path / "scenarios")]
        monkeypatch.setattr(sys, "argv", [*argv, "--targets-file", str(tmp_path / "targets.json"), "--max-iterations", "1"])
        run.main()
        assert pending == []
    printed = capsys.readouterr().out
    names = ("canonical", "kto", "grpo", "sft", "dpo")
    outputs = [part for name in names for part in (f"--{name}-output", str(tmp_path / f"{name}.jsonl"))]
    monkeypatch.setattr(sys, "argv", ["project", "--input", str(output), *outputs, "--sft-projection", "per_turn"])
    assert proj.main() == 0
    capsys.readouterr()
    return printed, {name: [json.loads(line) for line in (tmp_path / f"{name}.jsonl").read_text(encoding="utf-8").splitlines()] for name in names}


LONG = "word " * 400


def test_a_run_on_a_server_that_ignores_the_limit_passes_nothing_and_says_why(tmp_path, monkeypatch, capsys):
    replies = [reply for _ in range(3) for reply in (USER, *_thinks(LONG, LONG, LONG))]
    printed, rows = _whole_run(tmp_path, monkeypatch, capsys, replies, examples=3)
    assert "Passed: 0 (0.0%)" in printed and "Failed: 3 (100.0%)" in printed
    assert printed.count("[garden] thinking over the limit, or several thoughts in one reply (steps=3)") == 3
    assert len(rows["canonical"]) == 3 and rows["sft"] == rows["kto"] == rows["grpo"] == rows["dpo"] == []


def test_a_run_counts_only_the_answer_over_the_limit_as_failed(tmp_path, monkeypatch, capsys):
    clean, ended, over = _thinks("Load it.", "Set it.", "Say it."), _thinks("Load it.", CUT, "Say it."), _thinks("Load it.", LONG, "Say it.")
    printed, rows = _whole_run(tmp_path, monkeypatch, capsys, [USER, *clean, USER, *ended, USER, *over], examples=3)
    assert "Passed: 2 (66.7%)" in printed and "Failed: 1 (33.3%)" in printed
    assert printed.count("thinking over the limit") == 1
    # The clean answer whole, and the one the limit ended without that step.
    assert [row["source_example_id"] for row in rows["sft"]] == [
        "run.jsonl:0:turn1", "run.jsonl:0:turn2", "run.jsonl:0:turn3", "run.jsonl:1:turn1", "run.jsonl:1:turn3",
    ]
    assert LONG.strip() not in json.dumps(rows["sft"]) and CLOSING not in json.dumps(rows["sft"])


def test_a_server_that_does_not_keep_thinking_apart_fails_the_answer(rubrics):
    mixed = {**NATIVE_REPLIES[0], "content": f"<think>Hm.\n{CLOSING}</think>", "reasoning_content": ""}
    result, _, _ = _run([USER, mixed], rubrics)
    assert "native_thinking_settings_ignored" in result.stage_failures
    [problem] = _summary(result)["problems"]
    assert "doesn't keep thinking apart" in problem


def test_an_answer_that_failed_on_its_last_step_is_in_no_training_export(rubrics, tmp_path, monkeypatch, capsys):
    # The tools have run by then, so the environment has passed, and no review looks at this.
    mixed = {**NATIVE_REPLIES[2], "content": f"<think>CUTHERE {CLOSING}</think>Done: bed-2 is watered.", "reasoning_content": ""}
    result, _, _ = _run([USER, *_thinks("Load it.", "Set it."), mixed], rubrics)
    assert result.stage_failures == ["response", "native_thinking_settings_ignored"]
    assert result.example["metadata"]["environment"]["passed"] is True
    for flags in (("--sft-projection", "per_turn"), ("--sft-projection", "per_turn", "--grpo-projection", "tool_turns"), ()):
        _, rows = _export(tmp_path, monkeypatch, capsys, result, *flags)
        assert rows["sft"] == rows["kto"] == rows["grpo"] == rows["dpo"] == [], flags


# ---------------------------------------------------------------------------
# Refused before any model call
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("thinking", "message"),
    [
        ("on", "needs enabled"),
        ({}, "needs enabled"),
        ({"enabled": "true"}, "needs enabled"),
        ({"enabled": True, "limit": 20}, "nothing else"),
        ({"enabled": True, "limit_tokens": 20}, "need each other"),
        ({"enabled": True, "closing": CLOSING}, "need each other"),
        ({**LIMITED, "enabled": False}, "does nothing with enabled: false"),
        ({**LIMITED, "limit_tokens": 0}, "whole number, 1 or more"),
        ({**LIMITED, "limit_tokens": True}, "whole number, 1 or more"),
        ({**LIMITED, "limit_tokens": -1}, "whole number, 1 or more"),
        ({**LIMITED, "limit_tokens": 4096}, "must be below assistant_generation.max_tokens"),
        ({**LIMITED, "closing": " "}, "closing must be a non-empty text"),
        # The server stops writing the line at the end tag, so the whole line would never be found.
        ({**LIMITED, "closing": "I have to give the solution now.\n</think>\n\n"}, r"closing can't hold a tag or chat marker \(</think>\)"),
        ({**LIMITED, "closing": "Enough.<|im_end|>"}, "closing can't hold a tag or chat marker"),
        # Which tag ends a thought depends on the model, so every tag is refused, not a list of names.
        ({**LIMITED, "closing": "Enough.</seed:think>"}, r"closing can't hold a tag or chat marker \(</seed:think>\)"),
        ({**LIMITED, "closing": "Enough.\n</longcat_think>\n"}, r"closing can't hold a tag or chat marker \(</longcat_think>\)"),
        ({**LIMITED, "closing": "Enough. </thought>"}, r"closing can't hold a tag or chat marker \(</thought>\)"),
        ({**LIMITED, "closing": "Enough. <answer>"}, r"closing can't hold a tag or chat marker \(<answer>\)"),
    ],
)
def test_bad_settings_are_named(rubrics, thinking, message):
    with pytest.raises(ValueError, match=message):
        _run([], rubrics, thinking=thinking)


def test_settings_need_native_mode():
    with pytest.raises(ValueError, match="needs assistant_generation.mode: native"):
        thinking_settings({"assistant_generation": {"thinking": {"enabled": True}}})


def test_a_provider_that_would_ignore_the_settings_is_refused_at_the_start_of_the_batch(rubrics, monkeypatch):
    # Nothing listens on this port: a request would be an error of its own.
    scenario = _scenario({"enabled": True})
    monkeypatch.setattr(ScenarioLoader, "get_scenario", lambda self, key: scenario)
    generator = _generator(LMStudioClient(host="127.0.0.1", port=9, model="m"), rubrics)
    with pytest.raises(ValueError, match="works with the provider llama_server only; 'lmstudio' can't take these settings"):
        generator.check_targets({SCENARIO: 1})
    # Also when only the model that takes over after an error is elsewhere.
    generator = _generator(LlamaServerClient(host="127.0.0.1", port=9, model="m"), rubrics)
    generator.check_targets({SCENARIO: 1})
    scenario["assistant_generation"]["fallback_models"] = [{"provider": "lmstudio", "model": "other"}]
    with pytest.raises(ValueError, match="'lmstudio' can't take these settings"):
        generator.check_targets({SCENARIO: 1})


# ---------------------------------------------------------------------------
# Training rows
# ---------------------------------------------------------------------------


def _export(tmp_path, monkeypatch, capsys, result, *flags):
    source = tmp_path / "run.jsonl"
    source.write_text(json.dumps(result.example) + "\n", encoding="utf-8")
    names = ("canonical", "kto", "grpo", "sft", "dpo")
    outputs = [part for name in names for part in (f"--{name}-output", str(tmp_path / f"{name}.jsonl"))]
    monkeypatch.setattr(sys, "argv", ["project", "--input", str(source), *outputs, *flags])
    assert proj.main() == 0
    rows = {name: [json.loads(line) for line in (tmp_path / f"{name}.jsonl").read_text(encoding="utf-8").splitlines()] for name in names}
    return json.loads(capsys.readouterr().out), rows


def test_only_the_step_that_the_limit_ended_stays_out_of_per_turn_rows(rubrics, tmp_path, monkeypatch, capsys):
    result, _, _ = _run([USER, *_thinks("Load it.", CUT, "Say it.")], rubrics)
    summary, rows = _export(tmp_path, monkeypatch, capsys, result, "--sft-projection", "per_turn")
    assert [row["metadata"]["turn_index"] for row in rows["sft"]] == [1, 3]
    assert CLOSING not in json.dumps(rows["sft"])
    assert summary["sft_thinking_limit_turns_skipped"] == 1 and summary["thinking_limit_episodes"] == 1
    # The other rows stand for the whole answer.
    assert rows["kto"] == rows["grpo"] == rows["dpo"] == [] and len(rows["canonical"]) == 1


def test_steps_that_read_the_cut_off_thought_again_stay_out_too(rubrics, tmp_path, monkeypatch, capsys):
    # With resend_reasoning the model gets its earlier thinking back with every request.
    result, requests, _ = _run([USER, *_thinks("Load it.", CUT, "As I worked out above. Say it.")], rubrics, resend_reasoning=True)
    assert result.success and CUT in [message.get("reasoning_content") for message in requests[3]["messages"]]
    summary, rows = _export(tmp_path, monkeypatch, capsys, result, "--sft-projection", "per_turn", "--sft-include-earlier-reasoning")
    assert [row["metadata"]["turn_index"] for row in rows["sft"]] == [1]
    assert summary["sft_thinking_limit_turns_skipped"] == 2 and "worked out above" not in json.dumps(rows["sft"])


def test_the_cut_off_thought_is_not_kept_as_context_either(rubrics, tmp_path, monkeypatch, capsys):
    result, _, _ = _run([USER, *_thinks("Load it.", CUT, "Say it.")], rubrics)
    flags = ("--sft-projection", "per_turn", "--sft-include-earlier-reasoning")
    _, rows = _export(tmp_path, monkeypatch, capsys, result, *flags)
    first, last = rows["sft"]
    assert CLOSING not in json.dumps(rows["sft"])
    # The other steps' thinking stays, as the flag asks.
    steps = [message for message in last["conversations"] if message["role"] == "assistant"]
    assert [step.get("reasoning_content") for step in steps] == ["Load it.", None, "Say it."]
    assert "tool_calls" in steps[1]


def test_a_failed_try_with_a_cut_off_thought_is_never_a_kto_row(rubrics, tmp_path, monkeypatch, capsys):
    final = {"judge": {"rubric": "garden_reply", "max_retries": 1, "tries": 2}}
    whole = _thinks("Load it.", "Set it.", "Say it.")
    for first, second, kept in ((_thinks("Load it.", CUT, "Say it."), whole, ["run.jsonl:0"]), (whole, whole, ["run.jsonl:0:try1", "run.jsonl:0"])):
        tries_file = TriesFile(rubrics / f"{len(kept)}.jsonl")
        result, _, _ = _run([USER, *first, _verdict(0.2), *second, _verdict(0.2, **CLEAN)], rubrics, tries_file=tries_file, final_judge=final)
        # As a failed environment would leave them: a KTO negative for any other rollout.
        for try_row in (result.example, result.example["metadata"]["tries"]["attempts"][0]["example"]):
            try_row["metadata"]["environment"]["passed"] = False
            try_row["metadata"]["environment"]["episode_trace"]["stop_reason"] = "text_response_before_completion"
            try_row["metadata"]["labels"]["filter"]["kto_candidate_label"] = False
        _, rows = _export(tmp_path, monkeypatch, capsys, result, "--include-failed-tries")
        assert [row["source_example_id"] for row in rows["kto"]] == kept


def test_an_answer_within_the_limit_is_exported_like_any_other(rubrics, tmp_path, monkeypatch, capsys):
    result, _, _ = _run([USER, *_thinks("Load it.", "Set it.", "Say it.")], rubrics)
    summary, rows = _export(tmp_path, monkeypatch, capsys, result, "--sft-projection", "per_turn")
    assert len(rows["sft"]) == 3 and rows["kto"] and rows["grpo"]
    assert not [key for key in summary if "thinking_limit" in key]


# ---------------------------------------------------------------------------
# The provider
# ---------------------------------------------------------------------------


def test_the_provider_is_made_from_its_own_settings(monkeypatch):
    monkeypatch.setenv("LLAMA_SERVER_HOST", "127.0.0.2")
    monkeypatch.setenv("LLAMA_SERVER_PORT", "8123")
    client = create_client(provider="llama_server", model="m")
    assert isinstance(client, LlamaServerClient) and client.provider_name == "llama_server" and client.model_name == "m"
    assert client.api_url == "http://127.0.0.2:8123/v1/chat/completions"


def test_an_address_in_the_port_setting_only_stops_its_own_provider(monkeypatch):
    # What Kubernetes sets for a service called llama-server.
    monkeypatch.setenv("LLAMA_SERVER_PORT", "tcp://10.0.0.1:8080")
    assert create_client(provider="lmstudio", model="m").provider_name == "lmstudio"
    with pytest.raises(ValueError, match="LLAMA_SERVER_PORT must be a port number such as 8080, not 'tcp://10.0.0.1:8080'"):
        create_client(provider="llama_server", model="m")


def test_errors_name_the_right_server():
    client = LlamaServerClient(host="127.0.0.1", port=9, model="m")
    with pytest.raises(LLMConnectionError, match="(?s)Cannot connect to llama-server at .*llama-server -m model.gguf"):
        client.native_tool_chat([{"role": "user", "content": "Hi"}], [])
    with pytest.raises(LLMResponseError, match="llama-server chat request failed"):
        client.chat([{"role": "user", "content": "Hi"}])
    with pytest.raises(LLMConnectionError, match="llama-server could not count tokens"):
        client.count_tokens("Hi")
    with pytest.raises(LLMConnectionError, match="Cannot connect to LM Studio at"):
        LMStudioClient(host="127.0.0.1", port=9, model="m").native_tool_chat([{"role": "user", "content": "Hi"}], [])


def test_the_packaged_worker_never_needs_the_new_module():
    """Its file list is fixed and has no llama_server.py, so importing the factory must not load that."""
    code = "import sys, shared.llm.factory; sys.exit('shared.llm.providers.llama_server' in sys.modules)"
    assert subprocess.run([sys.executable, "-c", code], cwd=ROOT, stdin=subprocess.DEVNULL, timeout=60).returncode == 0
