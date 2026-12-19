"""Operator-enabled external command that runs scenario tool calls.

An application can check a model's tool calls with its own rules: the person
running generation or training points this executor at a command, and every
call to a scenario-supplied tool (see ``tool_loading.tools``) is sent to that
command instead of being simulated.

Security boundary:

* Only the operator enables it (SynthChat ``--tool-executor-config``, env-GRPO
  ``env_training.external_tool_executor``). Scenario and generated environment
  content can never configure it; such keys are rejected at session start.
* ``argv`` is a list and the process starts without a shell. The call travels
  as one JSON object on stdin, so model-produced text never reaches the command
  line.
* A wall-clock timeout and byte caps on stdout and stderr bound every call. The
  process (and on POSIX its process group) is killed when a limit is hit.
* The child sees only a small platform baseline of environment variables plus
  the names listed in ``env_passthrough``.
* A crash, timeout, oversized or malformed reply raises
  :class:`ExternalToolExecutorError`. It is never silently scored as the
  model's mistake.

Protocol (``synaptic-tool-call/v1``). Request on stdin::

    {"protocol": "synaptic-tool-call/v1", "tool": "...", "arguments": {...},
     "group": "..." | null, "loaded_groups": [...], "turn_index": 1}

Reply on stdout, one JSON object::

    {"status": "ok" | "error", "output": "...", "error": "...",
     "classification": "wrong_arguments"}

``output`` (status ok) and ``error`` (status error) are strings shown to the
model. ``classification`` is optional; ``wrong_arguments`` counts the call as a
wrong-arguments event.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

PROTOCOL = "synaptic-tool-call/v1"
CONFIG_KEY = "external_tool_executor"
REPLY_STATUSES = frozenset({"ok", "error"})
REPLY_CLASSIFICATIONS = frozenset({"wrong_arguments"})
_REPLY_KEYS = frozenset({"status", "output", "error", "classification"})
_CONFIG_KEYS = frozenset(
    {"argv", "timeout_seconds", "max_output_bytes", "max_stderr_bytes", "cwd", "tools", "env_passthrough"}
)
# Variables a child process commonly needs just to start (interpreter lookup,
# temp files, locale). Everything else must be named in env_passthrough.
_BASELINE_ENV = (
    "PATH",
    "PATHEXT",
    "SYSTEMROOT",
    "SYSTEMDRIVE",
    "WINDIR",
    "COMSPEC",
    "TEMP",
    "TMP",
    "TMPDIR",
    "HOME",
    "USERPROFILE",
    "LANG",
    "LC_ALL",
)
_STDERR_TAIL_CHARS = 2000
_READ_CHUNK = 65536


class ExternalToolExecutorError(RuntimeError):
    """The external command failed in a way that is not the model's fault."""


class ExternalExecutorConfigError(ValueError):
    """The operator's executor config is malformed."""


@dataclass(frozen=True)
class ExternalToolExecutorConfig:
    argv: Tuple[str, ...]
    timeout_seconds: float = 10.0
    max_output_bytes: int = 1_000_000
    max_stderr_bytes: int = 65_536
    cwd: Optional[str] = None
    tools: Optional[Tuple[str, ...]] = None
    env_passthrough: Tuple[str, ...] = ()

    @classmethod
    def from_mapping(cls, raw: Any, *, source: str = CONFIG_KEY) -> "ExternalToolExecutorConfig":
        if not isinstance(raw, Mapping):
            raise ExternalExecutorConfigError(f"{source} must be a mapping")
        unknown = sorted(set(raw) - _CONFIG_KEYS)
        if unknown:
            raise ExternalExecutorConfigError(
                f"{source}.{unknown[0]} is not a recognised key (allowed: {', '.join(sorted(_CONFIG_KEYS))})"
            )
        argv = raw.get("argv")
        if isinstance(argv, str):
            raise ExternalExecutorConfigError(
                f"{source}.argv must be a list of arguments, not a shell string (no shell is used)"
            )
        if not isinstance(argv, (list, tuple)) or not argv or not all(isinstance(item, str) and item for item in argv):
            raise ExternalExecutorConfigError(f"{source}.argv must be a non-empty list of non-empty strings")
        timeout = _positive_number(raw.get("timeout_seconds", cls.timeout_seconds), f"{source}.timeout_seconds")
        max_output = _positive_int(raw.get("max_output_bytes", cls.max_output_bytes), f"{source}.max_output_bytes")
        max_stderr = _positive_int(raw.get("max_stderr_bytes", cls.max_stderr_bytes), f"{source}.max_stderr_bytes")
        cwd = raw.get("cwd")
        if cwd is not None and (not isinstance(cwd, str) or not cwd.strip()):
            raise ExternalExecutorConfigError(f"{source}.cwd must be a non-empty path string")
        tools = raw.get("tools")
        if tools is not None:
            tools = _names(tools, f"{source}.tools")
        env_passthrough = _names(raw.get("env_passthrough", []), f"{source}.env_passthrough")
        return cls(
            argv=tuple(argv),
            timeout_seconds=timeout,
            max_output_bytes=max_output,
            max_stderr_bytes=max_stderr,
            cwd=cwd,
            tools=None if tools is None else tuple(tools),
            env_passthrough=tuple(env_passthrough),
        )

    @classmethod
    def load(cls, path: str | os.PathLike) -> "ExternalToolExecutorConfig":
        """Load ``external_tool_executor:`` from an operator YAML or JSON file."""
        import yaml

        file_path = Path(path)
        try:
            data = yaml.safe_load(file_path.read_text(encoding="utf-8"))
        except OSError as exc:
            raise ExternalExecutorConfigError(f"cannot read tool executor config {file_path}: {exc}") from None
        if not isinstance(data, Mapping) or CONFIG_KEY not in data:
            raise ExternalExecutorConfigError(f"{file_path} must contain a top-level '{CONFIG_KEY}' mapping")
        return cls.from_mapping(data[CONFIG_KEY], source=f"{file_path}:{CONFIG_KEY}")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "argv": list(self.argv),
            "timeout_seconds": self.timeout_seconds,
            "max_output_bytes": self.max_output_bytes,
            "max_stderr_bytes": self.max_stderr_bytes,
            "cwd": self.cwd,
            "tools": None if self.tools is None else list(self.tools),
            "env_passthrough": list(self.env_passthrough),
        }


@dataclass(frozen=True)
class ExternalToolReply:
    status: str
    output: Optional[str] = None
    error: Optional[str] = None
    classification: Optional[str] = None


class ExternalToolExecutor:
    """Runs one tool call per process invocation under the configured limits."""

    def __init__(self, config: ExternalToolExecutorConfig):
        self.config = config

    def handles(self, tool_name: str) -> bool:
        return self.config.tools is None or tool_name in self.config.tools

    def run(
        self,
        *,
        tool: str,
        arguments: Mapping[str, Any],
        group: Optional[str],
        loaded_groups: Sequence[str],
        turn_index: int,
    ) -> ExternalToolReply:
        request = {
            "protocol": PROTOCOL,
            "tool": tool,
            "arguments": dict(arguments),
            "group": group,
            "loaded_groups": list(loaded_groups),
            "turn_index": turn_index,
        }
        stdout, stderr = self._invoke(json.dumps(request, ensure_ascii=False).encode("utf-8"), tool)
        return self._parse_reply(stdout, stderr, tool)

    # -- process handling --------------------------------------------------

    def _child_env(self) -> Dict[str, str]:
        names = list(_BASELINE_ENV) + list(self.config.env_passthrough)
        env = {}
        for name in names:
            # Windows environment names are case-insensitive; os.environ
            # handles the lookup on each platform.
            value = os.environ.get(name)
            if value is not None:
                env[name] = value
        env.setdefault("PYTHONIOENCODING", "utf-8")
        return env

    def _invoke(self, payload: bytes, tool: str) -> Tuple[bytes, bytes]:
        config = self.config
        popen_kwargs: Dict[str, Any] = {
            "stdin": subprocess.PIPE,
            "stdout": subprocess.PIPE,
            "stderr": subprocess.PIPE,
            "cwd": config.cwd,
            "env": self._child_env(),
            "shell": False,
        }
        if sys.platform == "win32":
            popen_kwargs["creationflags"] = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
        else:
            popen_kwargs["start_new_session"] = True
        try:
            process = subprocess.Popen(list(config.argv), **popen_kwargs)
        except OSError as exc:
            raise ExternalToolExecutorError(
                f"tool executor could not start {config.argv[0]!r} for tool '{tool}': {exc}"
            ) from None

        overflow = threading.Event()
        stdout_buf: List[bytes] = []
        stderr_buf: List[bytes] = []

        def drain(stream, sink: List[bytes], limit: int, is_stdout: bool) -> None:
            total = 0
            try:
                while True:
                    chunk = stream.read1(_READ_CHUNK) if hasattr(stream, "read1") else stream.read(_READ_CHUNK)
                    if not chunk:
                        break
                    room = limit + 1 - total
                    if room > 0:
                        sink.append(chunk[:room])
                    total += len(chunk)
                    if total > limit and is_stdout:
                        overflow.set()
                        _kill_tree(process)
                        break
            except (OSError, ValueError):
                pass

        def feed() -> None:
            try:
                process.stdin.write(payload)
            except (BrokenPipeError, OSError, ValueError):
                pass
            finally:
                try:
                    process.stdin.close()
                except (OSError, ValueError):
                    pass

        threads = [
            threading.Thread(target=feed, daemon=True),
            threading.Thread(target=drain, args=(process.stdout, stdout_buf, config.max_output_bytes, True), daemon=True),
            threading.Thread(target=drain, args=(process.stderr, stderr_buf, config.max_stderr_bytes, False), daemon=True),
        ]
        for thread in threads:
            thread.start()
        timed_out = False
        try:
            process.wait(timeout=config.timeout_seconds)
        except subprocess.TimeoutExpired:
            timed_out = True
            _kill_tree(process)
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                pass
        for thread in threads:
            thread.join(timeout=5)
        for stream in (process.stdout, process.stderr):
            try:
                stream.close()
            except (OSError, ValueError):
                pass

        stdout = b"".join(stdout_buf)
        stderr = b"".join(stderr_buf)
        if timed_out:
            raise ExternalToolExecutorError(
                f"tool executor timed out after {config.timeout_seconds:g}s on tool '{tool}'"
                f"{_stderr_tail(stderr)}"
            )
        if overflow.is_set():
            raise ExternalToolExecutorError(
                f"tool executor output exceeded {config.max_output_bytes} bytes on tool '{tool}'"
            )
        if process.returncode != 0:
            raise ExternalToolExecutorError(
                f"tool executor exited with code {process.returncode} on tool '{tool}'{_stderr_tail(stderr)}"
            )
        return stdout, stderr

    def _parse_reply(self, stdout: bytes, stderr: bytes, tool: str) -> ExternalToolReply:
        def malformed(reason: str) -> ExternalToolExecutorError:
            return ExternalToolExecutorError(
                f"tool executor returned malformed output on tool '{tool}': {reason}{_stderr_tail(stderr)}"
            )

        try:
            text = stdout.decode("utf-8")
        except UnicodeDecodeError:
            raise malformed("stdout is not UTF-8") from None
        try:
            reply = json.loads(text)
        except json.JSONDecodeError as exc:
            raise malformed(f"stdout is not one JSON object ({exc.msg})") from None
        if not isinstance(reply, dict):
            raise malformed("expected a JSON object")
        unknown = sorted(set(reply) - _REPLY_KEYS)
        if unknown:
            raise malformed(f"unknown key '{unknown[0]}'")
        status = reply.get("status")
        if status not in REPLY_STATUSES:
            raise malformed("'status' must be 'ok' or 'error'")
        output = reply.get("output")
        error = reply.get("error")
        classification = reply.get("classification")
        if output is not None and not isinstance(output, str):
            raise malformed("'output' must be a string")
        if error is not None and not isinstance(error, str):
            raise malformed("'error' must be a string")
        if status == "error" and not error:
            raise malformed("status 'error' needs a non-empty 'error' message")
        if classification is not None and classification not in REPLY_CLASSIFICATIONS:
            raise malformed(f"'classification' must be one of {sorted(REPLY_CLASSIFICATIONS)}")
        return ExternalToolReply(status=status, output=output, error=error, classification=classification)


def reject_executor_keys(environment_config: Optional[Mapping[str, Any]]) -> None:
    """Environment configs (scenario or generated) may never configure an executor."""
    if not isinstance(environment_config, Mapping):
        return
    for key in environment_config:
        if "executor" in str(key).lower():
            raise ExternalExecutorConfigError(
                f"environment.{key} is not allowed: command execution can only be enabled by the person "
                "running generation or training (CLI or settings), never from scenario or generated content"
            )


def _kill_tree(process: subprocess.Popen) -> None:
    """Stop a process this executor started, including its children where possible."""
    if process.poll() is not None:
        return
    try:
        if sys.platform == "win32":
            subprocess.run(
                ["taskkill", "/T", "/F", "/PID", str(process.pid)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=10,
                check=False,
            )
        else:
            os.killpg(process.pid, signal.SIGKILL)
    except (OSError, subprocess.SubprocessError):
        pass
    if process.poll() is None:
        try:
            process.kill()
        except OSError:
            pass


def _stderr_tail(stderr: bytes) -> str:
    text = stderr.decode("utf-8", errors="replace").strip()
    if not text:
        return ""
    if len(text) > _STDERR_TAIL_CHARS:
        text = "..." + text[-_STDERR_TAIL_CHARS:]
    return f"; stderr: {text}"


def _positive_number(value: Any, where: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0:
        raise ExternalExecutorConfigError(f"{where} must be a positive number")
    return float(value)


def _positive_int(value: Any, where: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ExternalExecutorConfigError(f"{where} must be a positive integer")
    return value


def _names(value: Any, where: str) -> List[str]:
    if not isinstance(value, (list, tuple)) or not all(isinstance(item, str) and item.strip() for item in value):
        raise ExternalExecutorConfigError(f"{where} must be a list of names")
    return [item.strip() for item in value]
