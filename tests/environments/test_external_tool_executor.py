"""Operator-enabled external tool executor: protocol, limits and the security boundary.

Each test starts small Python child processes (``sys.executable``), so the
same tests run on Windows, macOS and Linux.
"""

from __future__ import annotations

import json
import re
import sys
import textwrap
import time
from pathlib import Path

import pytest

from shared.environments import EnvironmentValidator
from shared.environments.external_executor import (
    PROTOCOL,
    ExternalExecutorConfigError,
    ExternalToolExecutor,
    ExternalToolExecutorConfig,
    ExternalToolExecutorError,
)
from shared.environments.history import parse_history
from shared.environments.tool_loading import ToolLoadingConfigError

SCHEDULE_SCHEMA = {
    "type": "object",
    "properties": {"bed": {"type": "string"}, "time": {"type": "string"}},
    "required": ["bed", "time"],
    "additionalProperties": False,
}

CHECKER = """
import json, os, sys
request = json.loads(sys.stdin.buffer.read().decode("utf-8"))
mode = os.environ.get("CHECKER_MODE", "echo")
args = request["arguments"]
if request["tool"] == "watering_set" and args.get("time", "").startswith("25"):
    print(json.dumps({"status": "error", "error": "time must be before 24:00", "classification": "wrong_arguments"}))
elif request["tool"] == "watering_set" and args.get("bed") == "bed-9":
    print(json.dumps({"status": "error", "error": "bed-9 does not exist"}))
else:
    print(json.dumps({"status": "ok", "output": json.dumps({"seen": request, "secret": os.environ.get("CHECKER_SECRET")})}))
"""


def _script(tmp_path: Path, body: str, name: str = "checker.py") -> Path:
    path = tmp_path / name
    path.write_text(textwrap.dedent(body), encoding="utf-8")
    return path


def _executor(tmp_path, body=CHECKER, **config):
    script = _script(tmp_path, body)
    raw = {"argv": [sys.executable, str(script)], "timeout_seconds": 20, **config}
    return ExternalToolExecutor(ExternalToolExecutorConfig.from_mapping(raw))


def _run(executor, tool="watering_set", arguments=None):
    return executor.run(
        tool=tool,
        arguments=arguments if arguments is not None else {"bed": "bed-2", "time": "07:00"},
        group="watering",
        loaded_groups=["watering"],
        turn_index=2,
    )


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "raw, message",
    [
        ({"argv": "python checker.py"}, "not a shell string"),
        ({"argv": []}, "non-empty list"),
        ({"argv": ["python", ""]}, "non-empty list"),
        ({"argv": ["python"], "shell": True}, "shell is not a recognised key"),
        ({"argv": ["python"], "timeout_seconds": 0}, "timeout_seconds must be a positive number"),
        ({"argv": ["python"], "max_output_bytes": -1}, "max_output_bytes must be a positive integer"),
        ({"argv": ["python"], "tools": "watering_set"}, "tools must be a list of names"),
        ({"argv": ["python"], "send_episode_id": "yes"}, "send_episode_id must be true or false"),
    ],
)
def test_config_is_validated(raw, message):
    with pytest.raises(ExternalExecutorConfigError, match=message):
        ExternalToolExecutorConfig.from_mapping(raw)


def test_config_file_needs_the_top_level_key(tmp_path):
    good = tmp_path / "executor.yaml"
    good.write_text(f"external_tool_executor:\n  argv: [{json.dumps(sys.executable)}, checker.py]\n", encoding="utf-8")
    assert ExternalToolExecutorConfig.load(good).argv == (sys.executable, "checker.py")
    bad = tmp_path / "bad.yaml"
    bad.write_text("argv: [python]\n", encoding="utf-8")
    with pytest.raises(ExternalExecutorConfigError, match="top-level 'external_tool_executor'"):
        ExternalToolExecutorConfig.load(bad)


# ---------------------------------------------------------------------------
# Protocol and limits
# ---------------------------------------------------------------------------


def test_request_travels_on_stdin_without_a_shell(tmp_path):
    hostile = '"; echo pwned & del /q * ; $(rm -rf /) `whoami` | more'
    reply = _run(_executor(tmp_path), arguments={"bed": hostile, "time": "07:00"})
    assert reply.status == "ok"
    seen = json.loads(reply.output)["seen"]
    assert seen == {
        "protocol": PROTOCOL,
        "tool": "watering_set",
        "arguments": {"bed": hostile, "time": "07:00"},
        "group": "watering",
        "loaded_groups": ["watering"],
        "turn_index": 2,
    }


def test_episode_id_is_shared_by_one_episode_and_never_by_two(tmp_path):
    executor = _executor(tmp_path, send_episode_id=True)
    assert ExternalToolExecutorConfig.from_mapping(executor.config.to_dict()) == executor.config
    validator = EnvironmentValidator(backend="local", external_executor=executor)
    calls = [("load_tool_group", {"group": "watering"}), ("watering_set", {"bed": "bed-2", "time": "07:00"})]
    history = [
        {"user": "Water bed-2."},
        *({"tool_calls": [{"name": name, "arguments": arguments}]} for name, arguments in calls),
        {"assistant": "Done."},
    ]
    results = []
    for _ in range(2):
        environment = {**_environment(), "history": history}
        session = validator.start_session(system_prompt="", environment_config=environment)
        try:
            for step in parse_history(environment)[1:3]:
                session.execute_history_response(step["message"])
            session.execute_response(_response(*calls[1]))
            replies = [session.history_steps[1].executed_tools[0], session.executed_tools[0]]
            sent = {json.loads(reply.output)["seen"]["episode_id"] for reply in replies}
            results.append(session.finalize().to_dict())
        finally:
            session.close()
        assert sent == {results[-1]["episode_id"]}
    assert results[0]["episode_id"] != results[1]["episode_id"]
    assert all(re.fullmatch(r"[0-9a-f]{32}", result["episode_id"]) for result in results)
    # The shared executor itself never holds an episode's id.
    assert executor.episode_id is None


def test_episode_id_is_off_by_default(tmp_path):
    session = EnvironmentValidator(backend="local", external_executor=_executor(tmp_path)).start_session(
        system_prompt="", environment_config=_environment()
    )
    try:
        session.execute_response(_response("load_tool_group", {"group": "watering"}))
        step = session.execute_response(_response("watering_set", {"bed": "bed-2", "time": "07:00"}))
        assert "episode_id" not in json.loads(step.executed_tools[0].output)["seen"]
        assert "episode_id" not in session.finalize().to_dict()
    finally:
        session.close()


def test_child_sees_only_baseline_and_passthrough_variables(tmp_path, monkeypatch):
    monkeypatch.setenv("CHECKER_SECRET", "s3cret")
    hidden = _run(_executor(tmp_path))
    assert json.loads(hidden.output)["secret"] is None
    shown = _run(_executor(tmp_path, env_passthrough=["CHECKER_SECRET"]))
    assert json.loads(shown.output)["secret"] == "s3cret"


def test_error_replies_and_classification(tmp_path):
    executor = _executor(tmp_path)
    wrong = _run(executor, arguments={"bed": "bed-2", "time": "25:00"})
    assert (wrong.status, wrong.error, wrong.classification) == ("error", "time must be before 24:00", "wrong_arguments")
    missing = _run(executor, arguments={"bed": "bed-9", "time": "07:00"})
    assert (missing.status, missing.error, missing.classification) == ("error", "bed-9 does not exist", None)


def test_crash_is_a_clear_failure_with_stderr_tail(tmp_path):
    executor = _executor(tmp_path, "import sys\nsys.stderr.write('checker blew up')\nsys.exit(3)\n")
    with pytest.raises(ExternalToolExecutorError, match=r"exited with code 3 on tool 'watering_set'; stderr: checker blew up"):
        _run(executor)


def test_timeout_kills_the_command(tmp_path):
    executor = _executor(tmp_path, "import time\ntime.sleep(30)\n", timeout_seconds=1)
    started = time.monotonic()
    with pytest.raises(ExternalToolExecutorError, match="timed out after 1s"):
        _run(executor)
    assert time.monotonic() - started < 15


def test_oversized_output_is_rejected(tmp_path):
    executor = _executor(tmp_path, "import sys\nsys.stdout.write('x' * 200000)\nsys.stdout.flush()\n", max_output_bytes=1000)
    with pytest.raises(ExternalToolExecutorError, match="output exceeded 1000 bytes"):
        _run(executor)


@pytest.mark.parametrize(
    "body, reason",
    [
        ("print('not json')", "not one JSON object"),
        ("print('[1, 2]')", "expected a JSON object"),
        ("import json\nprint(json.dumps({'status': 'maybe'}))", "'status' must be 'ok' or 'error'"),
        ("import json\nprint(json.dumps({'status': 'ok', 'extra': 1}))", "unknown key 'extra'"),
        ("import json\nprint(json.dumps({'status': 'ok', 'output': 5}))", "'output' must be a string"),
        ("import json\nprint(json.dumps({'status': 'error'}))", "needs a non-empty 'error'"),
        ("import json\nprint(json.dumps({'status': 'ok', 'classification': 'x'}))", "'classification' must be one of"),
        ("import sys\nsys.stdout.buffer.write(b'\\xff\\xfe')", "not UTF-8"),
    ],
)
def test_malformed_replies_are_clear_failures(tmp_path, body, reason):
    with pytest.raises(ExternalToolExecutorError, match="malformed output on tool 'watering_set': .*" + re.escape(reason)):
        _run(_executor(tmp_path, body))


def test_missing_program_is_a_clear_failure():
    executor = ExternalToolExecutor(ExternalToolExecutorConfig.from_mapping({"argv": ["definitely-not-a-real-program-xyz"]}))
    with pytest.raises(ExternalToolExecutorError, match="could not start"):
        _run(executor)


# ---------------------------------------------------------------------------
# Session integration and the security boundary
# ---------------------------------------------------------------------------


def _environment(**extra):
    environment = {
        "loop": {"mode": "agentic"},
        "tool_loading": {
            "loader": {"name": "load_tool_group"},
            "starting_tools": ["beds_list"],
            "groups": {"watering": {"description": "Change watering schedules.", "tools": ["watering_set"]}},
            "tools": {
                "beds_list": {"description": "List beds.", "parameters": {"type": "object", "properties": {}}, "simulated_output": "bed-1"},
                "watering_set": {"description": "Set a schedule.", "parameters": SCHEDULE_SCHEMA},
            },
        },
    }
    environment.update(extra)
    return environment


def _response(name, args):
    return {"content": None, "tool_calls": [{"id": "c", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}]}


def test_session_sends_only_authorized_scenario_tool_calls_to_the_command(tmp_path):
    log = tmp_path / "calls.jsonl"
    body = f"""
    import json, sys
    request = json.loads(sys.stdin.read())
    with open({str(log)!r}, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(request) + "\\n")
    if request["arguments"].get("time") == "25:00":
        print(json.dumps({{"status": "error", "error": "bad time", "classification": "wrong_arguments"}}))
    else:
        print(json.dumps({{"status": "ok", "output": "checked " + request["tool"]}}))
    """
    validator = EnvironmentValidator(backend="local", external_executor=_executor(tmp_path, body))
    session = validator.start_session(system_prompt="", environment_config=_environment())
    try:
        blocked = session.execute_response(_response("watering_set", {"bed": "bed-2", "time": "07:00"}))
        assert blocked.executed_tools[0].status == "blocked"
        loaded = session.execute_response(_response("load_tool_group", {"group": "watering"}))
        assert loaded.executed_tools[0].output.startswith("Loaded tool group")
        bad_schema = session.execute_response(_response("watering_set", {"bed": "bed-2"}))
        assert bad_schema.executed_tools[0].status == "error"
        rejected = session.execute_response(_response("watering_set", {"bed": "bed-2", "time": "25:00"}))
        assert (rejected.executed_tools[0].status, rejected.executed_tools[0].error) == ("error", "bad time")
        assert [issue.code for issue in rejected.issues] == ["tool_loading.wrong_arguments"]
        assert rejected.recoverable_error is True
        ok = session.execute_response(_response("watering_set", {"bed": "bed-2", "time": "07:00"}))
        assert (ok.executed_tools[0].status, ok.executed_tools[0].output) == ("ok", "checked watering_set")
        counts = session.finalize().tool_loading["counts"]
        assert counts["wrong_arguments"] == 2 and counts["call_before_load"] == 1
    finally:
        session.close()
    calls = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
    # Only schema-valid calls to loaded tools reached the command; never the loader.
    assert [(call["tool"], call["arguments"]["time"], call["turn_index"]) for call in calls] == [
        ("watering_set", "25:00", 4),
        ("watering_set", "07:00", 5),
    ]


def test_executor_tool_list_limits_which_tools_it_runs(tmp_path):
    executor = _executor(tmp_path, tools=["watering_set"])
    validator = EnvironmentValidator(backend="local", external_executor=executor)
    session = validator.start_session(system_prompt="", environment_config=_environment())
    try:
        step = session.execute_response(_response("beds_list", {}))
        assert step.executed_tools[0].output == "bed-1"  # simulated, not sent to the command
    finally:
        session.close()


def test_command_failure_stops_the_episode_instead_of_blaming_the_model(tmp_path):
    executor = _executor(tmp_path, "import sys\nsys.exit(1)\n")
    validator = EnvironmentValidator(backend="local", external_executor=executor)
    session = validator.start_session(system_prompt="", environment_config=_environment())
    try:
        with pytest.raises(ExternalToolExecutorError, match="exited with code 1"):
            session.execute_response(_response("beds_list", {}))
    finally:
        session.close()


@pytest.mark.parametrize(
    "environment, error",
    [
        (_environment(external_tool_executor={"argv": ["python", "x.py"]}), ExternalExecutorConfigError),
        (_environment(my_executor="python x.py"), ExternalExecutorConfigError),
    ],
)
def test_environment_content_cannot_enable_command_execution(environment, error):
    with pytest.raises(error, match="can only be enabled by the person"):
        EnvironmentValidator(backend="local").start_session(system_prompt="", environment_config=environment)


def test_tool_loading_block_cannot_enable_command_execution():
    environment = _environment()
    environment["tool_loading"]["tools"]["watering_set"]["command"] = ["python", "x.py"]
    with pytest.raises(ToolLoadingConfigError, match="can only be enabled by the person"):
        EnvironmentValidator(backend="local").start_session(system_prompt="", environment_config=environment)


def test_without_an_executor_scenario_tools_stay_simulated():
    validator = EnvironmentValidator(backend="local")
    session = validator.start_session(system_prompt="", environment_config=_environment())
    try:
        step = session.execute_response(_response("beds_list", {}))
        assert step.executed_tools[0].output == "bed-1"
    finally:
        session.close()


# ---------------------------------------------------------------------------
# Operator opt-in surfaces and the example checker
# ---------------------------------------------------------------------------

ROOT = Path(__file__).resolve().parents[2]


def _cli_args(**overrides):
    import argparse

    values = dict(
        env_backend="local",
        env_template=None,
        env_timeout=None,
        env_api_key=None,
        env_tool_schema=None,
        env_exec_config=None,
        tool_executor_config=None,
    )
    values.update(overrides)
    return argparse.Namespace(**values)


def test_synthchat_cli_flag_enables_the_executor_and_workers_keep_it(tmp_path):
    from SynthChat.parallel.workers import create_environment_validator_from_options, serialize_environment_options
    from SynthChat.run import create_environment_validator

    config = tmp_path / "executor.yaml"
    config.write_text(
        "external_tool_executor:\n"
        f"  argv: [{json.dumps(sys.executable)}, checker.py]\n"
        "  timeout_seconds: 3\n",
        encoding="utf-8",
    )
    assert create_environment_validator({}, _cli_args()).external_executor is None
    validator = create_environment_validator({}, _cli_args(tool_executor_config=str(config)))
    assert validator.external_executor.config.argv == (sys.executable, "checker.py")
    assert validator.external_executor.config.timeout_seconds == 3.0

    rebuilt = create_environment_validator_from_options(serialize_environment_options(validator))
    assert rebuilt.external_executor.config == validator.external_executor.config
    plain = create_environment_validator_from_options(
        serialize_environment_options(create_environment_validator({}, _cli_args()))
    )
    assert plain.external_executor is None

    with pytest.raises(SystemExit, match="needs an environment backend"):
        create_environment_validator({}, _cli_args(env_backend="none", tool_executor_config=str(config)))


def test_grpo_training_config_enables_the_executor(monkeypatch):
    sys.path.insert(0, str(ROOT / "Trainers" / "grpo" / "src"))
    import env_rollout

    seen = {}

    def fake_episode(**kwargs):
        seen.update(kwargs)
        raise RuntimeError("stop")

    monkeypatch.setattr(env_rollout, "_run_single_episode", fake_episode)
    rollout = env_rollout.build_rollout_func(
        registry={"p": object()},
        env_training_cfg={"external_tool_executor": {"argv": [sys.executable, "checker.py"], "timeout_seconds": 2}},
        use_vllm=False,
        runtime_support={"has_env_mask": True},
    )
    with pytest.raises(RuntimeError, match="stop"):
        rollout(["p"], trainer=None)
    assert seen["external_executor"].config.argv == (sys.executable, "checker.py")

    with pytest.raises(ExternalExecutorConfigError, match="env_training.external_tool_executor.argv must be a list"):
        env_rollout.build_rollout_func(
            registry={},
            env_training_cfg={"external_tool_executor": {"argv": "python checker.py"}},
            use_vllm=False,
            runtime_support={"has_env_mask": True},
        )


def test_example_checker_drives_the_example_scenario():
    import yaml

    scenario = yaml.safe_load((ROOT / "SynthChat" / "scenarios" / "tool_loading_example.yaml").read_text(encoding="utf-8"))
    environment = scenario["scenarios"]["tool_loading_garden_watering"]["environment"]
    config = ExternalToolExecutorConfig.load(ROOT / "examples" / "tool_executor" / "executor.yaml")
    config = ExternalToolExecutorConfig.from_mapping({**config.to_dict(), "argv": [sys.executable, *config.argv[1:]], "cwd": str(ROOT)})
    validator = EnvironmentValidator(backend="local", external_executor=ExternalToolExecutor(config))
    session = validator.start_session(system_prompt="", environment_config=environment)
    try:
        session.execute_response(_response("load_tool_group", {"group": "watering"}))
        bad = session.execute_response(_response("watering_set_schedule", {"bed": "bed-2", "time": "25:00", "minutes": 10}))
        assert bad.executed_tools[0].error == "time must be a real 24-hour time (00:00 to 23:59)."
        good = session.execute_response(_response("watering_set_schedule", {"bed": "bed-2", "time": "07:00", "minutes": 10}))
        assert good.executed_tools[0].output == "bed-2 will be watered daily at 07:00 for 10 minutes."
        result = session.finalize()
        assert result.passed is True
        assert result.tool_loading["counts"]["wrong_arguments"] == 1
    finally:
        session.close()


# ---------------------------------------------------------------------------
# Lingering child processes: the whole call stays within the limit
# ---------------------------------------------------------------------------

# Time the executor may add after the configured timeout for cleanup (kill,
# reap, drain). Tests allow a little more for slow CI machines.
CLEANUP_MARGIN = 6.0

LINGERING_PARENT = """
import json, os, subprocess, sys, time
sys.stdin.buffer.read()
pid_file = {pid_file!r}
child = subprocess.Popen(
    [sys.executable, "-c", "import os, time; open(%r, 'w').write(str(os.getpid())); time.sleep(20)" % pid_file],
    stdout={child_stdout},
)
while not os.path.exists(pid_file) or not open(pid_file).read():
    time.sleep(0.01)
print(json.dumps({{"status": "ok", "output": "hi"}}), flush=True)
{after}
"""


def _pid_alive(pid: int) -> bool:
    try:
        import psutil
    except ImportError:
        import os

        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return False
        except PermissionError:
            return True
        return True
    try:
        return psutil.Process(pid).status() != psutil.STATUS_ZOMBIE
    except psutil.NoSuchProcess:
        return False


def _wait_dead(pid: int, seconds: float = 5.0) -> bool:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if not _pid_alive(pid):
            return True
        time.sleep(0.05)
    return not _pid_alive(pid)


@pytest.mark.parametrize("holder", ["stdout", "stderr"])
def test_clean_exit_returns_promptly_and_stops_a_child_holding_output(tmp_path, holder):
    pid_file = tmp_path / "child.pid"
    body = LINGERING_PARENT.format(
        pid_file=str(pid_file),
        child_stdout="None" if holder == "stdout" else "subprocess.DEVNULL",
        after="",
    )
    executor = _executor(tmp_path, body, timeout_seconds=10)
    started = time.monotonic()
    reply = _run(executor)
    elapsed = time.monotonic() - started
    assert (reply.status, reply.output) == ("ok", "hi")
    assert elapsed < 8, f"call took {elapsed:.1f}s; a child holding {holder} must not extend it"
    assert _wait_dead(int(pid_file.read_text())), "the child left running by the command was not stopped"


def test_timeout_with_a_lingering_child_is_bounded_and_stops_everything(tmp_path):
    pid_file = tmp_path / "child.pid"
    body = LINGERING_PARENT.format(pid_file=str(pid_file), child_stdout="None", after="time.sleep(20)")
    executor = _executor(tmp_path, body, timeout_seconds=2)
    started = time.monotonic()
    with pytest.raises(ExternalToolExecutorError, match="timed out after 2s"):
        _run(executor)
    elapsed = time.monotonic() - started
    assert elapsed < 2 + CLEANUP_MARGIN, f"call took {elapsed:.1f}s"
    assert _wait_dead(int(pid_file.read_text()))


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX shell background job")
def test_background_shell_job_does_not_extend_the_call():
    command = 'cat >/dev/null; echo \'{"status":"ok","output":"hi"}\'; sleep 25 &'
    executor = ExternalToolExecutor(
        ExternalToolExecutorConfig.from_mapping({"argv": ["/bin/sh", "-c", command], "timeout_seconds": 3})
    )
    started = time.monotonic()
    reply = _run(executor)
    elapsed = time.monotonic() - started
    assert (reply.status, reply.output) == ("ok", "hi")
    assert elapsed < 3 + CLEANUP_MARGIN, f"call took {elapsed:.1f}s"


def _kill_pid(pid: int) -> None:
    try:
        import psutil

        psutil.Process(pid).kill()
    except Exception:  # noqa: BLE001 - best effort cleanup of the test's own child
        try:
            import os
            import signal

            os.kill(pid, signal.SIGKILL if hasattr(signal, "SIGKILL") else signal.SIGTERM)
        except OSError:
            pass


def test_children_that_cannot_be_stopped_fail_loudly_within_the_bound(tmp_path, monkeypatch):
    """Where nothing can stop leftover processes, the call still ends on time and fails."""
    from shared.environments import external_executor as module

    monkeypatch.setattr(module._ProcessTree, "stop_all", lambda self, deadline: None)
    pid_file = tmp_path / "child.pid"
    body = LINGERING_PARENT.format(pid_file=str(pid_file), child_stdout="None", after="")
    executor = _executor(tmp_path, body, timeout_seconds=10)
    started = time.monotonic()
    try:
        with pytest.raises(ExternalToolExecutorError, match="still hold its output and could not be stopped"):
            _run(executor)
        assert time.monotonic() - started < CLEANUP_MARGIN
    finally:
        _kill_pid(int(pid_file.read_text()))


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX fallback without non-reaping exit detection")
def test_posix_fallback_signals_the_group_only_while_the_leader_runs(tmp_path, monkeypatch):
    import os
    import select

    monkeypatch.delattr(os, "waitid", raising=False)
    monkeypatch.delattr(select, "kqueue", raising=False)
    # Timeout: the leader is still running, so the group is signalled and the child stops.
    pid_file = tmp_path / "timeout.pid"
    body = LINGERING_PARENT.format(pid_file=str(pid_file), child_stdout="None", after="time.sleep(20)")
    with pytest.raises(ExternalToolExecutorError, match="timed out"):
        _run(_executor(tmp_path, body, timeout_seconds=2))
    assert _wait_dead(int(pid_file.read_text()))
    # Clean exit: the leader was reaped, so its group id is never signalled;
    # the child holding stdout makes the call fail instead of hanging.
    pid_file = tmp_path / "exit.pid"
    body = LINGERING_PARENT.format(pid_file=str(pid_file), child_stdout="None", after="")
    started = time.monotonic()
    try:
        with pytest.raises(ExternalToolExecutorError, match="could not be stopped"):
            _run(_executor(tmp_path, body, timeout_seconds=10))
        assert time.monotonic() - started < CLEANUP_MARGIN
        assert _pid_alive(int(pid_file.read_text()))
    finally:
        _kill_pid(int(pid_file.read_text()))


@pytest.mark.skipif(sys.platform != "win32", reason="Windows Job Object fallback")
def test_windows_without_a_job_object_stays_bounded(tmp_path, monkeypatch):
    from shared.environments import external_executor as module

    monkeypatch.setattr(module._WindowsJob, "attach", classmethod(lambda cls, pid: None))
    pid_file = tmp_path / "child.pid"
    body = LINGERING_PARENT.format(pid_file=str(pid_file), child_stdout="None", after="")
    started = time.monotonic()
    try:
        # taskkill /T cannot find children of an exited parent: fail, on time.
        with pytest.raises(ExternalToolExecutorError, match="could not be stopped"):
            _run(_executor(tmp_path, body, timeout_seconds=10))
        assert time.monotonic() - started < CLEANUP_MARGIN
    finally:
        _kill_pid(int(pid_file.read_text()))
