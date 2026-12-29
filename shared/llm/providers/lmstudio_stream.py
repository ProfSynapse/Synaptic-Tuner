"""Opt-in monitoring for LM Studio's single-choice, text-only SSE replies."""

import logging
import time
from typing import Any

from ..base import BaseLLMClient
from ..exceptions import LLMConnectionError, LLMResponseError

_LOG = logging.getLogger(__name__)
_TEXT = ("content", "reasoning_content", "reasoning", "thinking")
_MIN_SPAN = 2048
_MAX_PERIOD = 2048
_COPIES = 8
_STRIDE = 256
_HISTORY = _MAX_PERIOD * _COPIES
_BLOCK = 4096
_FRAGMENT = 32


class _Tail:
    """Check a bounded suffix at fixed character offsets, independent of chunking."""

    def __init__(self, *, reasoning: bool = False):
        self.reasoning = reasoning
        self.copied_blocks = 0
        self.block_chars = 0
        self.text = ""
        self.remaining = _STRIDE

    def feed(self, chunk: str) -> None:
        start = 0
        while start < len(chunk):
            end = min(start + self.remaining, len(chunk))
            self.text = (self.text + chunk[start:end])[-(_HISTORY + _BLOCK):]
            self.remaining -= end - start
            start = end
            if not self.remaining:
                self.check()
                self.remaining = _STRIDE
                if self.reasoning:
                    self.block_chars += _STRIDE
                    if self.block_chars == _BLOCK:
                        self.block_chars = 0
                        self._check_reuse()

    def _check_reuse(self) -> None:
        # Changing a word on each lap defeats an exact suffix check. Compare
        # disjoint fragments with earlier text, never with their own block.
        if len(self.text) < _HISTORY + _BLOCK:
            return
        history, block = self.text[:-_BLOCK], self.text[-_BLOCK:]
        hits = sum(
            block[i:i + _FRAGMENT] in history
            for i in range(0, _BLOCK, _FRAGMENT)
        )
        if hits * _FRAGMENT < 0.9 * _BLOCK:
            self.copied_blocks = 0
            return
        self.copied_blocks += 1
        if self.copied_blocks >= 3:
            raise LLMResponseError(
                "LM Studio stopped for suspected repetition in reasoning "
                "(at least 90% reuse in three consecutive 4096-character blocks)"
            )

    def check(self) -> None:
        text = self.text
        if len(text) < _MIN_SPAN:
            return
        # Every possible period must repeat the last 64 characters. Include
        # overlapping matches for short cycles, including one repeated token.
        anchor = text[-64:]
        limit = min(len(text) // _COPIES, _MAX_PERIOD)
        end = len(text) - 1
        while True:
            pos = text.rfind(anchor, len(text) - limit - len(anchor), end)
            if pos < 0:
                return
            period = len(text) - len(anchor) - pos
            span = max(_MIN_SPAN, period * _COPIES)
            if text[-span:-period] == text[-span + period:]:
                raise LLMResponseError(
                    f"LM Studio stopped for repetition (period {period}, span {span} characters)"
                )
            end = pos + len(anchor) - 1


# Limit a single unfinished SSE event, never the number of events in a reply.
_MAX_EVENT_BYTES = 1024 * 1024


def _events(response, deadline):
    # Check incoming bytes, not just completed lines. A peer can otherwise
    # keep resetting its read timeout without ever sending a newline.
    line = bytearray()
    data = bytearray()
    for chunk in response.iter_content(chunk_size=1):
        if time.monotonic() >= deadline:
            raise LLMConnectionError("LM Studio stream deadline exceeded")
        for byte in chunk:
            if byte != 10:
                line.append(byte)
                if len(data) + len(line) > _MAX_EVENT_BYTES:
                    raise LLMResponseError("Oversized LM Studio stream event")
                continue
            if line.endswith(b"\r"):
                line.pop()
            if line:
                if line.startswith(b"data:"):
                    data.extend(line[5:])
                    data.append(10)
                elif not line.startswith(b":"):
                    raise LLMResponseError("Unexpected LM Studio stream field")
                line.clear()
                continue
            if not data:
                continue
            # Only a blank line commits an event, including the final marker.
            if data.strip() == b"[DONE]":
                return
            try:
                event = BaseLLMClient._parse_structured(data.decode("utf-8"))
            except (ValueError, LLMResponseError):
                raise LLMResponseError("Invalid LM Studio stream JSON") from None
            data.clear()
            if not isinstance(event, dict) or "error" in event:
                raise LLMResponseError("LM Studio stream error")
            yield event
    raise LLMResponseError("LM Studio stream ended without [DONE]")


def read_completion(response, deadline: float) -> dict[str, Any]:
    """Return only a complete text response. Never log fragments or use them as a fallback."""
    tails = {field: _Tail(reasoning=field != "content") for field in _TEXT}
    pieces: dict[str, list[str]] = {}
    result: dict[str, Any] = {}
    finish = None
    total = 0
    reasoning_chars = 0
    for event in _events(response, deadline):
        for field in ("id", "model"):
            if field in event:
                if result.setdefault(field, event[field]) != event[field]:
                    raise LLMResponseError("LM Studio stream identity changed")
        if event.get("usage") is not None:
            result["usage"] = event["usage"]
        choices = event.get("choices")
        if choices == [] and finish is not None and isinstance(event.get("usage"), dict):
            continue
        if not isinstance(choices, list) or len(choices) != 1 or finish is not None:
            raise LLMResponseError("Unexpected LM Studio stream choices")
        choice = choices[0]
        if not isinstance(choice, dict) or choice.get("index", 0) != 0:
            raise LLMResponseError("Unexpected LM Studio stream index")
        delta = choice.get("delta")
        if not isinstance(delta, dict) or delta.get("role", "assistant") != "assistant":
            raise LLMResponseError("Invalid LM Studio text delta")
        for field, value in delta.items():
            if field == "role" or value is None:
                continue
            if field not in tails or not isinstance(value, str):
                raise LLMResponseError("Unexpected non-text LM Studio delta")
            tails[field].feed(value)
            pieces.setdefault(field, []).append(value)
            if field != "content":
                reasoning_chars += len(value)
            if total < 32768 <= total + len(value):
                _LOG.warning(
                    "Long LM Studio response (%d characters, %d in separate reasoning fields), continuing",
                    total + len(value), reasoning_chars,
                )
            total += len(value)
        finish = choice.get("finish_reason")
    if finish != "stop":
        raise LLMResponseError("LM Studio stream did not finish normally")
    for tail in tails.values():
        tail.check()
    message = {field: "".join(parts) for field, parts in pieces.items()}
    message.setdefault("content", "")
    message["role"] = "assistant"
    result["choices"] = [{"index": 0, "message": message, "finish_reason": finish}]
    return result
