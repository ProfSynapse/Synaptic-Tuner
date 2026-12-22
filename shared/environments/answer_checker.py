"""Operator-enabled external command that checks finished answers.

Some mistakes can only be found by the application itself: whether an
invoice's lines add up, or whether what it saved is right. The person running
generation points this checker at a command, and scenarios ask it for checks by
id (``final_judge.checks`` with ``command: true``). It runs once per finished
answer.

It has the security boundary and limits of the tool executor (see
external_executor.py): only the operator can set the command (SynthChat
``--answer-checker-config``), it starts without a shell, gets its request on
stdin and sees a small set of environment variables plus ``env_passthrough``.
Unlike there, a failure never stops the job: a check that can't be done says
nothing about the answer, so SynthChat records each check asked for as
``error``.

Protocol (``synaptic-answer-check/v1``). Request on stdin::

    {"protocol": "synaptic-answer-check/v1", "scenario": "...",
     "episode_id": "..." | null, "checks": ["total"],
     "conversation": [{"role": "user", "content": "..."}, ...]}

``episode_id`` is the one that the tool executor got with every call of this
answer (null without ``send_episode_id``), so an application can look at what
those calls left behind.

Reply on stdout, one JSON object with exactly the checks asked for::

    {"checks": {"total": {"result": "pass" | "fail" | "error", "detail": "..."}}}

``detail`` is optional. It is saved for a person and never goes to a model.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from .external_executor import (
    ExternalExecutorConfigError, ExternalToolExecutorConfig, ExternalToolExecutorError, _names, run_command,
)

PROTOCOL = "synaptic-answer-check/v1"
CONFIG_KEY = "answer_checker"
RESULTS = ("pass", "fail", "error")
_COMMAND_KEYS = {"argv", "timeout_seconds", "max_output_bytes", "max_stderr_bytes", "cwd", "env_passthrough"}
# Half of a character that takes two units in UTF-16: what is left when a program cuts a text in the middle of
# an emoji and writes it as JSON. It can't be saved as UTF-8.
_HALF_CHARACTER = re.compile("[\ud800-\udfff]")


@dataclass(frozen=True)
class AnswerChecker:
    command: ExternalToolExecutorConfig
    # The ids it can answer, so a scenario that asks for another is refused before the run.
    checks: Tuple[str, ...]

    @classmethod
    def from_mapping(cls, raw: Any, *, source: str = CONFIG_KEY) -> "AnswerChecker":
        if not isinstance(raw, Mapping):
            raise ExternalExecutorConfigError(f"{source} must be a mapping")
        unknown = sorted(str(key) for key in set(raw) - _COMMAND_KEYS - {"checks"})
        if unknown:
            allowed = ", ".join(sorted(_COMMAND_KEYS | {"checks"}))
            raise ExternalExecutorConfigError(f"{source}.{unknown[0]} is not a recognised key (allowed: {allowed})")
        checks = _names(raw.get("checks"), f"{source}.checks")
        if not checks or len(set(checks)) != len(checks):
            raise ExternalExecutorConfigError(f"{source}.checks must list the ids the command answers, each once")
        command = ExternalToolExecutorConfig.from_mapping({key: raw[key] for key in _COMMAND_KEYS if key in raw}, source=source)
        return cls(command, tuple(checks))

    @classmethod
    def load(cls, path: str | os.PathLike) -> "AnswerChecker":
        """Load ``answer_checker:`` from an operator YAML or JSON file."""
        import yaml

        file_path = Path(path)
        try:
            data = yaml.safe_load(file_path.read_text(encoding="utf-8"))
        except OSError as exc:
            raise ExternalExecutorConfigError(f"cannot read answer checker config {file_path}: {exc}") from None
        if not isinstance(data, Mapping) or CONFIG_KEY not in data:
            raise ExternalExecutorConfigError(f"{file_path} must contain a top-level '{CONFIG_KEY}' mapping")
        return cls.from_mapping(data[CONFIG_KEY], source=f"{file_path}:{CONFIG_KEY}")

    def try_out(self) -> None:
        """One request without any checks. Raises when the command can't even answer that.

        Otherwise a misspelled path would only show after a whole run, with
        every answer paid for and none checked.
        """
        self.run([], scenario="", episode_id=None, conversation=[])

    def run(
        self, checks: Sequence[str], *, scenario: str, episode_id: Optional[str], conversation: List[Dict[str, Any]]
    ) -> Dict[str, Tuple[str, Optional[str]]]:
        """``(result, detail)`` for each check id. Raises ExternalToolExecutorError when the command failed."""
        request = {
            "protocol": PROTOCOL,
            "scenario": scenario,
            "episode_id": episode_id,
            "checks": list(checks),
            "conversation": conversation,
        }
        try:
            # Escaped, so a lone surrogate in a model's text can't break the request.
            payload = json.dumps(request).encode("ascii")
        except RecursionError:
            raise ExternalToolExecutorError(f"answer checker can't be asked on scenario '{scenario}': the conversation is nested too deeply") from None
        stdout, _ = run_command(self.command, payload, name="answer checker", about=f"on scenario '{scenario}'")
        return _parse_reply(stdout, checks)


def _parse_reply(stdout: bytes, checks: Sequence[str]) -> Dict[str, Tuple[str, Optional[str]]]:
    def malformed(reason: str) -> ExternalToolExecutorError:
        return ExternalToolExecutorError(f"answer checker returned malformed output: {reason}")

    def no_key_twice(pairs: List[Tuple[str, Any]]) -> Dict[str, Any]:
        found: Dict[str, Any] = {}
        for key, value in pairs:
            if key in found:
                # The last one would count, and nobody could see that there was another.
                raise _KeyTwice(f"the key {json.dumps(key)} is there twice")
            found[key] = value
        return found

    try:
        reply = json.loads(stdout.decode("utf-8"), object_pairs_hook=no_key_twice)
    except _KeyTwice as exc:
        raise malformed(str(exc)) from None
    except RecursionError:
        raise malformed("stdout is nested too deeply") from None
    except ValueError:
        raise malformed("stdout is not one JSON object in UTF-8") from None
    if not isinstance(reply, dict) or set(reply) != {"checks"} or not isinstance(reply["checks"], dict):
        raise malformed('expected {"checks": {...}}')
    answered = reply["checks"]
    if set(answered) != set(checks):
        raise malformed(f"it was asked for {sorted(checks)} and answered {sorted(answered)}")
    results = {}
    for check in checks:
        entry = answered[check]
        if not isinstance(entry, dict) or set(entry) - {"result", "detail"} or entry.get("result") not in RESULTS:
            raise malformed(f"'{check}' needs a result (pass, fail or error) and may have a detail, nothing else")
        if not isinstance(entry.get("detail"), (str, type(None))):
            raise malformed(f"the detail of '{check}' must be a text")
        detail = entry.get("detail")
        results[check] = (entry["result"], detail if detail is None else _HALF_CHARACTER.sub("\ufffd", detail))
    return results


class _KeyTwice(Exception):
    pass
