"""Started thinking for the native teacher: begin the assistant's thinking at chosen points.

``assistant_generation.started_thinking`` (off unless present) makes the teacher
think at points where a deployed model should, by starting its thinking with a
short neutral opening that the model continues. The request gains one final
assistant message, ``think_open + opening``, which the server continues instead
of starting a new turn; the model closes the thinking itself (``think_close``)
and goes on to its reply or tool calls.

Points (``at``):

* ``new_request``: the step that answers the request opening the episode.
* ``after_error``: a step after a tool call that did not complete, or that
  completed with a failure (``failed_results``).
* ``first_change``: the first step that calls one of ``change_tools``.
* ``final_answer``: a text reply after at least ``final_after_tool_steps`` tool
  steps.

The first two are known before the model answers, so those steps are started
at once. The last two are only known once the model has chosen, so the step is
asked normally; if it is a first change or such a final answer and its thinking
is empty, that answer is discarded before any tool runs and the step is asked
once more with the thinking started. A result that merely surprises the model
can't be told apart by code, so it is not a point.

Openings are picked from ``openings`` with a random generator seeded from
``seed``, the episode's seed id and rollout, the turn and the point, so a run
can be repeated. The opening is recorded in the teacher summary, never in the
saved thinking: the row keeps only what the model wrote after it, so training
data never contains an opening. Openings should be whole sentences; whether
the continuation starts like a sentence of its own is recorded per step
(``reads_alone``), so rows whose thinking leans on the opening can be left out.

The continued thinking is read from the reply's ``content`` up to
``think_close``: a server that did not see the thinking start (LM Studio, for
one) returns it there and leaves ``reasoning_content`` empty. A started reply
whose thinking does not close (the token limit, no closing tag, or a closing tag
in the wrong form) is asked once more with a different opening; if that does
not close either, the step fails. A try that did not close never runs a tool
and none of its text is saved; ``retried_unclosed`` records why, its length and
its opening.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

POINTS = ("new_request", "after_error", "first_change", "final_answer")
KNOWN_BEFORE = ("new_request", "after_error")
# A closing tag in some other form than think_close, for example "</we>".
_TAG_CLOSE = re.compile(r"</[A-Za-z_]{1,24}\s*>")
# A sentence of its own: a capital, a digit, a quote or bracket, a heading, or a list bullet.
_SENTENCE_START = re.compile(r"^(?:[-*\u2022]\s|[\"'(\u2018\u201c#\dA-Z\u00c0-\u00de])")


@dataclass(frozen=True)
class FailedResult:
    """A completed tool result counts as failed when the value at ``path`` (dotted, in the result's JSON) is present and not one of ``ok``."""

    path: Tuple[str, ...]
    ok: Tuple[Any, ...]

    def failed(self, result: Any) -> bool:
        value: Any = result
        for key in self.path:
            if not isinstance(value, Mapping) or key not in value:
                return False
            value = value[key]
        return value not in self.ok


@dataclass(frozen=True)
class StartedThinkingConfig:
    at: Tuple[str, ...]
    openings: Tuple[str, ...]
    change_tools: Tuple[str, ...]
    failed_results: Tuple[FailedResult, ...]
    final_after_tool_steps: int
    seed: int
    think_open: str
    think_close: str

    @classmethod
    def from_mapping(cls, raw: Any) -> "StartedThinkingConfig":
        where = "assistant_generation.started_thinking"
        if not isinstance(raw, Mapping):
            raise ValueError(f"{where} must be a mapping")
        unknown = sorted(set(raw) - {"at", "openings", "change_tools", "failed_results", "final_after_tool_steps", "seed", "think_open", "think_close"})
        if unknown:
            raise ValueError(f"{where}: unknown key(s) {unknown}")
        at = raw.get("at")
        if not isinstance(at, list) or not at or any(point not in POINTS for point in at) or len(set(at)) != len(at):
            raise ValueError(f"{where}.at must be a non-empty list of distinct points from {list(POINTS)}")
        openings = raw.get("openings")
        if not isinstance(openings, list) or not openings or any(not isinstance(o, str) or not o.strip() for o in openings):
            raise ValueError(f"{where}.openings must be a non-empty list of non-empty strings")
        change_tools = raw.get("change_tools", [])
        if not isinstance(change_tools, list) or any(not isinstance(t, str) or not t for t in change_tools):
            raise ValueError(f"{where}.change_tools must be a list of tool names")
        if "first_change" in at and not change_tools:
            raise ValueError(f"{where}: first_change needs change_tools, the calls that change something")
        failed: List[FailedResult] = []
        for index, rule in enumerate(raw.get("failed_results", []) or []):
            if not isinstance(rule, Mapping) or set(rule) != {"path", "ok"} or not isinstance(rule["path"], str) or not rule["path"] or not isinstance(rule["ok"], list):
                raise ValueError(f"{where}.failed_results[{index}] must be {{path: 'a.b', ok: [values that mean success]}}")
            failed.append(FailedResult(tuple(rule["path"].split(".")), tuple(rule["ok"])))
        steps = raw.get("final_after_tool_steps", 2)
        if isinstance(steps, bool) or not isinstance(steps, int) or steps < 0:
            raise ValueError(f"{where}.final_after_tool_steps must be a whole number of at least 0")
        seed = raw.get("seed", 0)
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise ValueError(f"{where}.seed must be a whole number")
        think_open = raw.get("think_open", "<think>\n")
        think_close = raw.get("think_close", "</think>")
        if not isinstance(think_open, str) or not think_open or not isinstance(think_close, str) or not think_close:
            raise ValueError(f"{where}.think_open and think_close must be non-empty strings")
        return cls(tuple(at), tuple(o.strip() for o in openings), tuple(change_tools), tuple(failed), steps, seed, think_open, think_close)


def _result_json(content: Any) -> Any:
    if not isinstance(content, str):
        return content
    try:
        return json.loads(content)
    except json.JSONDecodeError:
        return None


class StartedThinking:
    """The started-thinking state of one episode: which point a step is, its opening, and the record."""

    def __init__(self, config: StartedThinkingConfig, episode_key: str):
        self.config = config
        self.episode_key = episode_key
        self.changed = False
        self.steps: List[Dict[str, Any]] = []
        self.failures = 0

    # ---- which point a step is -------------------------------------------------

    def point_before(self, messages: Sequence[Mapping[str, Any]], turn_index: int, follows_error: bool) -> Optional[str]:
        """``new_request`` or ``after_error`` when the step is one, and that point is on."""
        last = messages[-1] if messages else {}
        if "new_request" in self.config.at and turn_index == 1 and last.get("role") == "user":
            return "new_request"
        if "after_error" in self.config.at and last.get("role") == "tool":
            if follows_error or any(self._failed(message) for message in self._trailing_tool_messages(messages)):
                return "after_error"
        return None

    def point_after(self, messages: Sequence[Mapping[str, Any]], reply: Mapping[str, Any]) -> Optional[str]:
        """``first_change`` or ``final_answer`` when the answer is one, its thinking is empty, and that point is on."""
        if (reply.get("reasoning_content") or "").strip():
            return None
        calls = [call for call in reply.get("tool_calls") or [] if isinstance(call, Mapping)]
        if "first_change" in self.config.at and not self.changed and self._changes(calls):
            return "first_change"
        if "final_answer" in self.config.at and not calls and (reply.get("content") or "").strip():
            tool_steps = sum(1 for message in messages if message.get("role") == "assistant" and message.get("tool_calls"))
            if tool_steps >= self.config.final_after_tool_steps:
                return "final_answer"
        return None

    def note(self, reply: Mapping[str, Any]) -> None:
        """After the step's final answer: a change call means the first change has happened."""
        if self._changes([call for call in reply.get("tool_calls") or [] if isinstance(call, Mapping)]):
            self.changed = True

    # ---- starting and reading back ---------------------------------------------

    def opening(self, turn_index: int, point: str, avoid: Optional[str] = None) -> str:
        """The step's opening, from the seed; for a second try, a different one (``avoid``) when there is one."""
        key = f"{self.config.seed}|{self.episode_key}|{turn_index}|{point}" + ("" if avoid is None else "|again")
        rng = random.Random(int.from_bytes(hashlib.sha256(key.encode("utf-8")).digest()[:8], "big"))
        choices = [o for o in self.config.openings if o != avoid] or list(self.config.openings)
        return rng.choice(choices)

    def prefix(self, opening: str) -> Dict[str, Any]:
        """The final assistant message the server continues."""
        return {"role": "assistant", "content": f"{self.config.think_open}{opening}"}

    def read(self, reply: Mapping[str, Any]) -> Tuple[Optional[str], Optional[str], Optional[str]]:
        """(thinking after the opening, the reply text after the thinking, why it counts as unclosed).

        Unclosed means: cut off at the token limit (``token_limit``), a closing tag in the wrong form
        such as ``</we>`` (``garbled_tag``, even when tool calls follow it), or no closing tag at all
        (``no_tag``). Nothing is repaired and no end is guessed.
        """
        content = reply.get("content") if isinstance(reply.get("content"), str) else ""
        close = self.config.think_close
        if close not in content:
            if reply.get("finish_reason") == "length":
                return None, None, "token_limit"
            return None, None, ("garbled_tag" if _TAG_CLOSE.search(content) else "no_tag")
        thinking, rest = content.split(close, 1)
        return thinking.strip(), (rest.strip() or None), None

    def record(
        self,
        *,
        turn_index: int,
        point: str,
        opening: str,
        asked_again: bool,
        thinking: Optional[str],
        failure: Optional[str],
        discarded: Optional[Mapping[str, Any]],
        retried_unclosed: Optional[Mapping[str, Any]] = None,
    ) -> None:
        entry: Dict[str, Any] = {"turn_index": turn_index, "point": point, "opening": opening, "asked_again": asked_again}
        if retried_unclosed is not None:
            # The first started try that did not close: why, how long, its opening. None of its text.
            entry["retried_unclosed"] = dict(retried_unclosed)
        if thinking is not None:
            entry["thinking_chars"] = len(thinking)
            entry["reads_alone"] = bool(_SENTENCE_START.match(thinking))
        if discarded is not None:
            entry["discarded_calls"] = [((call.get("function") or {}).get("name")) for call in discarded.get("tool_calls") or [] if isinstance(call, Mapping)]
            entry["discarded_text"] = bool((discarded.get("content") or "").strip())
        if failure is not None:
            entry["failure"] = failure
            self.failures += 1
        self.steps.append(entry)

    def summary(self) -> Dict[str, Any]:
        return {
            "at": list(self.config.at),
            "started": len(self.steps),
            "asked_again": sum(1 for step in self.steps if step["asked_again"]),
            "retried_unclosed": sum(1 for step in self.steps if "retried_unclosed" in step),
            "unclosed_reasons": {
                reason: sum(1 for step in self.steps if (step.get("retried_unclosed") or {}).get("reason") == reason)
                for reason in ("token_limit", "no_tag", "garbled_tag")
            },
            "failures": self.failures,
            "by_point": {point: sum(1 for step in self.steps if step["point"] == point) for point in self.config.at},
            "steps": self.steps,
        }

    # ---- helpers ---------------------------------------------------------------

    def _changes(self, calls: Sequence[Mapping[str, Any]]) -> bool:
        return any((call.get("function") or {}).get("name") in self.config.change_tools for call in calls)

    def _failed(self, message: Mapping[str, Any]) -> bool:
        result = _result_json(message.get("content"))
        return any(rule.failed(result) for rule in self.config.failed_results)

    @staticmethod
    def _trailing_tool_messages(messages: Sequence[Mapping[str, Any]]) -> List[Mapping[str, Any]]:
        trailing: List[Mapping[str, Any]] = []
        for message in reversed(messages):
            if message.get("role") != "tool":
                break
            trailing.append(message)
        return trailing
