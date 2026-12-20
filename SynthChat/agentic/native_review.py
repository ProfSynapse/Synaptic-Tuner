"""Review native proposals before they enter the environment or transcript."""

from __future__ import annotations

import json
from typing import Any, Callable

from shared.agentic_loop import ReviewStopped


def review_schema(config: dict) -> dict:
    limit = config.get("max_corrections", 2)
    if type(limit) is not int or not 0 <= limit <= 2:
        raise ValueError("max_corrections must be an integer from 0 to 2")
    hints = config.get("hints")
    if (
        not isinstance(hints, dict)
        or not hints
        or not all(
            isinstance(key, str)
            and key.isidentifier()
            and key not in {"accept", "flag"}
            and isinstance(value, str)
            and value.strip()
            and len(value) <= 320
            for key, value in hints.items()
        )
    ):
        raise ValueError(
            "native_retry requires named, nonempty hints of at most 320 characters"
        )
    return {
        "type": "object",
        "properties": {
            "decision": {"type": "string", "enum": ["accept", "flag", *hints]}
        },
        "required": ["decision"],
        "additionalProperties": False,
    }


def _visible(message: dict) -> dict:
    return {
        k: v
        for k, v in message.items()
        if k not in ("reasoning_content", "reasoning_tokens")
    }


def _hinted(messages, hint):
    # Never append a synthetic user turn after a tool result. Only the current
    # teacher request sees the configured hint, never free text from the judge.
    view = [dict(m) for m in messages]
    if view and view[0]["role"] == "system":
        view[0]["content"] = (view[0].get("content") or "") + "\n\n" + hint
    else:
        view.insert(0, {"role": "system", "content": hint})
    return view


class NativeReview:
    def __init__(
        self, config: dict, judge: Callable, tools: Callable, validate: Callable
    ):
        self.limit = config.get("max_corrections", 2)
        self.hints = config["hints"]
        self.judge = judge
        self.tools = tools
        self.validate = validate
        self.turns: list[dict[str, Any]] = []
        self.failed = False

    def wrap(self, respond: Callable) -> Callable:
        def reviewed(messages, turn_index):
            turn = {"turn_index": turn_index, "decision": "FAILED", "rejected": []}
            self.turns.append(turn)
            hint = None
            latency = 0.0
            for attempt in range(self.limit + 1):
                response = respond(
                    _hinted(messages, hint) if hint else messages, turn_index
                )
                latency += response.latency_s
                message = response.message
                if not self.validate(message)["passed"] or not (
                    message.get("tool_calls") or (message.get("content") or "").strip()
                ):
                    return self._stop(turn, "invalid_proposal")
                # Each verdict, including the last, uses the original evidence.
                # No hints, rejected proposals, hidden task criteria or reasoning.
                result = self.judge(
                    {
                        "turn_index": turn_index,
                        "proposal": {
                            "messages": [_visible(m) for m in messages],
                            "tools": self.tools(),
                            "action": _visible(message),
                        },
                    }
                )
                latency += result.latency_s or 0
                raw = result.raw_output
                choice = (
                    raw.get("decision")
                    if isinstance(raw, dict) and set(raw) == {"decision"}
                    else None
                )
                if result.error or not isinstance(choice, str):
                    return self._stop(turn, "missing_verdict")
                if choice in ("accept", "flag"):
                    encoded = json.dumps(message, ensure_ascii=False).casefold()
                    if any(
                        json.dumps(self.hints[r["reason"]], ensure_ascii=False)[
                            1:-1
                        ].casefold()
                        in encoded
                        for r in turn["rejected"]
                    ):
                        return self._stop(turn, "copied_hint")
                    turn["decision"] = (
                        "FLAG"
                        if choice == "flag"
                        else ("REPLACE" if attempt else "PASS")
                    )
                    response.latency_s = latency
                    return response
                if choice not in self.hints:
                    return self._stop(turn, "unknown_verdict")
                turn["rejected"].append(
                    {"reason": choice, "proposal": _visible(message)}
                )
                hint = self.hints[choice]
            return self._stop(turn, "corrections_exhausted")

        return reviewed

    def _stop(self, turn, reason):
        self.failed = True
        turn["failure"] = reason
        raise ReviewStopped

    def summary(self):
        return {
            "mode": "native_retry",
            "max_corrections": self.limit,
            "failed": self.failed,
            "turns": self.turns,
        }
