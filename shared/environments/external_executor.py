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
* A wall-clock timeout and byte caps on stdout and stderr bound every call. A
  call returns within ``timeout_seconds`` plus a fixed 2-second cleanup
  allowance, even when the command leaves processes running.
* Everything the command starts is stopped when the call ends: its process
  group on POSIX (only while the group leader is unreaped, so a reused id is
  never signalled) and a Job Object on Windows. Processes left running after a
  clean exit are stopped and the reply written before exit is used. Where they
  cannot be stopped and still hold the output pipes, the call fails.
* The child sees only a small platform baseline of environment variables plus
  the names listed in ``env_passthrough``.
* A crash, timeout, oversized or malformed reply raises
  :class:`ExternalToolExecutorError`. It is never silently scored as the
  model's mistake.

Protocol (``synaptic-tool-call/v1``). Request on stdin::

    {"protocol": "synaptic-tool-call/v1", "tool": "...", "arguments": {...},
     "group": "..." | null, "loaded_groups": [...], "turn_index": 1}

With ``send_episode_id: true`` the request also has ``"episode_id"``: a random
id, the same for every call of one episode and never used by another, so the
command can keep a separate state for each episode.

Reply on stdout, one JSON object::

    {"status": "ok" | "error", "output": "...", "error": "...",
     "classification": "wrong_arguments"}

``output`` (status ok) and ``error`` (status error) are strings shown to the
model. ``classification`` is optional; ``wrong_arguments`` counts the call as a
wrong-arguments event. In ``tool_list`` delivery the built-in answer to such a
call leaves ``error`` out; an application shows it with its own
``invalid_arguments`` template (``{message}``).
"""

from __future__ import annotations

import json
import os
import re
import select
import signal
import subprocess
import sys
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

PROTOCOL = "synaptic-tool-call/v1"
CONFIG_KEY = "external_tool_executor"
REPLY_STATUSES = frozenset({"ok", "error"})
REPLY_CLASSIFICATIONS = frozenset({"wrong_arguments"})
_REPLY_KEYS = frozenset({"status", "output", "error", "classification"})
_CONFIG_KEYS = frozenset(
    {"argv", "timeout_seconds", "max_output_bytes", "max_stderr_bytes", "cwd", "tools", "env_passthrough", "send_episode_id"}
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
# Half of a character that takes two units in UTF-16, as a text cut in the middle of an emoji leaves it.
_HALF_CHARACTER = re.compile("[\ud800-\udfff]")
_READ_CHUNK = 65536
# Fixed time added to the configured timeout for stopping, reaping and
# draining. A call never takes longer than timeout_seconds plus this.
_CLEANUP_ALLOWANCE_SECONDS = 2.0
_POLL_SECONDS = 0.02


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
    # Opt-in: a command written before this field may reject unknown keys.
    send_episode_id: bool = False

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
        send_episode_id = raw.get("send_episode_id", False)
        if not isinstance(send_episode_id, bool):
            raise ExternalExecutorConfigError(f"{source}.send_episode_id must be true or false")
        return cls(
            argv=tuple(argv),
            timeout_seconds=timeout,
            max_output_bytes=max_output,
            max_stderr_bytes=max_stderr,
            cwd=cwd,
            tools=None if tools is None else tuple(tools),
            env_passthrough=tuple(env_passthrough),
            send_episode_id=send_episode_id,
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
            "send_episode_id": self.send_episode_id,
        }


@dataclass(frozen=True)
class ExternalToolReply:
    status: str
    output: Optional[str] = None
    error: Optional[str] = None
    classification: Optional[str] = None


class ExternalToolExecutor:
    """Runs one tool call per process invocation under the configured limits."""

    def __init__(self, config: ExternalToolExecutorConfig, episode_id: Optional[str] = None):
        self.config = config
        # Sent with every call when set (see for_episode).
        self.episode_id = episode_id

    def for_episode(self) -> "ExternalToolExecutor":
        """The executor for one new episode: with a fresh id when the operator asked for ids."""
        if not self.config.send_episode_id:
            return self
        return ExternalToolExecutor(self.config, episode_id=uuid.uuid4().hex)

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
        if self.episode_id is not None:
            request["episode_id"] = self.episode_id
        # Half of a character in a model's arguments has no bytes in UTF-8, so it goes as its escape.
        text = _HALF_CHARACTER.sub(lambda half: f"\\u{ord(half.group()):04x}", json.dumps(request, ensure_ascii=False))
        stdout, stderr = self._invoke(text.encode("utf-8"), tool)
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
        """Run the command once. Returns within the timeout plus a fixed cleanup allowance."""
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
        deadline = time.monotonic() + config.timeout_seconds
        try:
            process = subprocess.Popen(list(config.argv), **popen_kwargs)
        except OSError as exc:
            raise ExternalToolExecutorError(
                f"tool executor could not start {config.argv[0]!r} for tool '{tool}': {exc}"
            ) from None
        tree = _ProcessTree(process)

        overflow = threading.Event()
        stdout_buf: List[bytes] = []
        stderr_buf: List[bytes] = []
        threads = [
            threading.Thread(target=_feed, args=(process.stdin, payload), daemon=True),
            threading.Thread(
                target=_drain,
                args=(process.stdout, stdout_buf, config.max_output_bytes, overflow),
                daemon=True,
            ),
            threading.Thread(
                target=_drain,
                args=(process.stderr, stderr_buf, config.max_stderr_bytes, None),
                daemon=True,
            ),
        ]
        for thread in threads:
            thread.start()

        outcome = "exited"
        while not tree.exited():
            if overflow.is_set():
                outcome = "overflow"
                break
            if time.monotonic() >= deadline:
                outcome = "timeout"
                break
            time.sleep(_POLL_SECONDS)

        # Stop everything the command started (and the command itself when it
        # is still running), then reap and drain within a fixed allowance.
        # Processes the command leaves behind after a clean exit are stopped
        # too; its reply is what it wrote before exiting.
        cleanup_deadline = time.monotonic() + _CLEANUP_ALLOWANCE_SECONDS
        tree.stop_all(cleanup_deadline)
        tree.reap(cleanup_deadline)
        readers = threads[1:]
        for thread in readers:
            thread.join(max(0.0, cleanup_deadline - time.monotonic()))
        stuck = any(thread.is_alive() for thread in readers)
        tree.close()
        # Each reader closes its own pipe after its last read. A reader still
        # blocked keeps its pipe open: closing it here could block (Windows
        # C runtime descriptor lock) or hand the number to an unrelated file.

        stdout = b"".join(stdout_buf)
        stderr = b"".join(stderr_buf)
        if outcome == "timeout":
            raise ExternalToolExecutorError(
                f"tool executor timed out after {config.timeout_seconds:g}s on tool '{tool}'"
                f"{_stderr_tail(stderr)}"
            )
        if outcome == "overflow" or overflow.is_set():
            raise ExternalToolExecutorError(
                f"tool executor output exceeded {config.max_output_bytes} bytes on tool '{tool}'"
            )
        if stuck:
            raise ExternalToolExecutorError(
                f"tool executor exited on tool '{tool}' but processes it started still hold its output "
                "and could not be stopped on this platform"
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
        except RecursionError:
            # Otherwise it would count as the model's mistake, like any other error in a call.
            raise malformed("stdout is nested too deeply") from None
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


def _feed(stream, payload: bytes) -> None:
    try:
        stream.write(payload)
    except (BrokenPipeError, OSError, ValueError):
        pass
    finally:
        try:
            stream.close()
        except (OSError, ValueError):
            pass


def _drain(stream, sink: List[bytes], limit: int, overflow: Optional[threading.Event]) -> None:
    """Read a pipe with raw ``os.read`` (no buffered-reader lock to block cleanup).

    Keeps at most ``limit + 1`` bytes. With ``overflow`` (stdout) it stops and
    signals once the limit is passed; without it (stderr) it keeps draining so
    the command never blocks on a full pipe. The thread owns the stream and
    closes it only after its own last read, so no other thread ever closes a
    pipe under a blocked read.
    """
    total = 0
    try:
        fd = stream.fileno()
        while True:
            try:
                chunk = os.read(fd, _READ_CHUNK)
            except OSError:
                return
            if not chunk:
                return
            room = limit + 1 - total
            if room > 0:
                sink.append(chunk[:room])
            total += len(chunk)
            if total > limit and overflow is not None:
                overflow.set()
                return
    finally:
        try:
            stream.close()
        except (OSError, ValueError):
            pass


class _ProcessTree:
    """The started command plus every process it starts, so all can be stopped.

    POSIX: the command leads a new session/process group. Its exit is detected
    without reaping it (Linux ``waitid(WNOWAIT)``, macOS/BSD kqueue
    ``NOTE_EXIT``). An unreaped leader keeps the group id in use, so
    ``killpg`` can never reach a reused id. Where neither is available the
    leader is reaped on exit and the group is signalled only while the leader
    is still running.

    Windows: the command is placed in a Job Object; terminating the job stops
    its descendants even after the command itself has exited. If the job
    cannot be created, ``taskkill /T`` is used while the command still runs.
    """

    def __init__(self, process: subprocess.Popen):
        self.process = process
        self._exited = False
        self._reaped = False
        self._kqueue = None
        self._job = None
        if sys.platform == "win32":
            self._job = _WindowsJob.attach(process.pid)
            return
        if sys.platform.startswith("linux") and hasattr(os, "waitid") and hasattr(os, "WNOWAIT"):
            self._mode = "waitid"
        elif hasattr(select, "kqueue"):
            self._mode = "kqueue"
            try:
                self._kqueue = select.kqueue()
                event = select.kevent(
                    process.pid,
                    filter=select.KQ_FILTER_PROC,
                    flags=select.KQ_EV_ADD | select.KQ_EV_ONESHOT,
                    fflags=select.KQ_NOTE_EXIT,
                )
                self._kqueue.control([event], 0, 0)
            except ProcessLookupError:
                self._exited = True  # already exited; still unreaped, so the group id is ours
            except (OSError, AttributeError):
                self._close_kqueue()
                self._mode = "reap"
        else:
            self._mode = "reap"

    def exited(self) -> bool:
        if self._exited:
            return True
        if sys.platform == "win32":
            self._exited = self.process.poll() is not None
        elif self._mode == "waitid":
            try:
                self._exited = os.waitid(os.P_PID, self.process.pid, os.WEXITED | os.WNOHANG | os.WNOWAIT) is not None
            except ChildProcessError:
                self._exited = True
        elif self._mode == "kqueue":
            try:
                self._exited = bool(self._kqueue.control(None, 1, 0))
            except OSError:
                self._close_kqueue()
                self._mode = "reap"
                return self.exited()
        else:
            self._exited = self.process.poll() is not None
            self._reaped = self._exited
        return self._exited

    def stop_all(self, deadline: float) -> None:
        if sys.platform == "win32":
            if self._job is not None:
                self._job.terminate()
            elif self.process.poll() is None:
                _taskkill_tree(self.process.pid, deadline)
            if self.process.poll() is None:
                try:
                    self.process.kill()
                except OSError:
                    pass
            return
        if not self._reaped:
            try:
                os.killpg(self.process.pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass

    def reap(self, deadline: float) -> None:
        try:
            self.process.wait(timeout=max(0.0, deadline - time.monotonic()))
            self._reaped = True
        except subprocess.TimeoutExpired:
            pass

    def _close_kqueue(self) -> None:
        if self._kqueue is not None:
            self._kqueue.close()
            self._kqueue = None

    def close(self) -> None:
        self._close_kqueue()
        if self._job is not None:
            self._job.close()


class _WindowsJob:
    """Minimal Job Object wrapper (kill-on-close) via ctypes."""

    _PROCESS_SET_QUOTA = 0x0100
    _PROCESS_TERMINATE = 0x0001
    _JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x2000
    _JOB_OBJECT_EXTENDED_LIMIT_INFORMATION_CLASS = 9

    def __init__(self, kernel32, handle):
        self._kernel32 = kernel32
        self._handle = handle

    @classmethod
    def attach(cls, pid: int) -> Optional["_WindowsJob"]:
        try:
            import ctypes
            from ctypes import wintypes

            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            kernel32.CreateJobObjectW.restype = wintypes.HANDLE
            kernel32.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
            kernel32.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
            kernel32.OpenProcess.restype = wintypes.HANDLE
            kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
            kernel32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
            kernel32.TerminateJobObject.argtypes = [wintypes.HANDLE, wintypes.UINT]
            kernel32.CloseHandle.argtypes = [wintypes.HANDLE]

            class IoCounters(ctypes.Structure):
                _fields_ = [(name, ctypes.c_ulonglong) for name in (
                    "ReadOperationCount", "WriteOperationCount", "OtherOperationCount",
                    "ReadTransferCount", "WriteTransferCount", "OtherTransferCount")]

            class BasicLimits(ctypes.Structure):
                _fields_ = [
                    ("PerProcessUserTimeLimit", ctypes.c_int64),
                    ("PerJobUserTimeLimit", ctypes.c_int64),
                    ("LimitFlags", wintypes.DWORD),
                    ("MinimumWorkingSetSize", ctypes.c_size_t),
                    ("MaximumWorkingSetSize", ctypes.c_size_t),
                    ("ActiveProcessLimit", wintypes.DWORD),
                    ("Affinity", ctypes.c_size_t),
                    ("PriorityClass", wintypes.DWORD),
                    ("SchedulingClass", wintypes.DWORD),
                ]

            class ExtendedLimits(ctypes.Structure):
                _fields_ = [
                    ("BasicLimitInformation", BasicLimits),
                    ("IoInfo", IoCounters),
                    ("ProcessMemoryLimit", ctypes.c_size_t),
                    ("JobMemoryLimit", ctypes.c_size_t),
                    ("PeakProcessMemoryUsed", ctypes.c_size_t),
                    ("PeakJobMemoryUsed", ctypes.c_size_t),
                ]

            job = kernel32.CreateJobObjectW(None, None)
            if not job:
                return None
            limits = ExtendedLimits()
            limits.BasicLimitInformation.LimitFlags = cls._JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
            kernel32.SetInformationJobObject(
                job, cls._JOB_OBJECT_EXTENDED_LIMIT_INFORMATION_CLASS, ctypes.byref(limits), ctypes.sizeof(limits)
            )
            process_handle = kernel32.OpenProcess(cls._PROCESS_SET_QUOTA | cls._PROCESS_TERMINATE, False, pid)
            assigned = bool(process_handle) and bool(kernel32.AssignProcessToJobObject(job, process_handle))
            if process_handle:
                kernel32.CloseHandle(process_handle)
            if not assigned:
                kernel32.CloseHandle(job)
                return None
            return cls(kernel32, job)
        except (OSError, AttributeError):
            return None

    def terminate(self) -> None:
        if self._handle:
            self._kernel32.TerminateJobObject(self._handle, 1)

    def close(self) -> None:
        if self._handle:
            self._kernel32.CloseHandle(self._handle)
            self._handle = None


def _taskkill_tree(pid: int, deadline: float) -> None:
    """Windows fallback when no Job Object could be used (finds live descendants only)."""
    try:
        subprocess.run(
            ["taskkill", "/T", "/F", "/PID", str(pid)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=max(0.1, deadline - time.monotonic()),
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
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
