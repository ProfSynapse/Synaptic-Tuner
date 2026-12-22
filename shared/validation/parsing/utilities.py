"""Shared parsing utilities for response and tool call parsers.

This module provides common utilities used across the parsing module,
reducing code duplication and providing a single source of truth for
shared functionality.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import List, Optional


def fix_json_newlines(json_str: str) -> str:
    """Fix literal newlines inside JSON string values.

    Models sometimes output literal newlines inside JSON strings instead of
    escaped \\n sequences. This makes the JSON invalid.

    This function attempts to fix this by escaping newlines that appear
    inside string values (between quotes).

    Args:
        json_str: Potentially malformed JSON string

    Returns:
        Fixed JSON string with escaped newlines

    Example:
        >>> malformed = '{"key": "value with\nliteral newline"}'
        >>> fixed = fix_json_newlines(malformed)
        >>> fixed
        '{"key": "value with\\nliteral newline"}'
    """
    # Strategy: find all string values and escape newlines within them
    result = []
    in_string = False
    escape_next = False
    i = 0

    while i < len(json_str):
        char = json_str[i]

        if escape_next:
            result.append(char)
            escape_next = False
            i += 1
            continue

        if char == '\\':
            escape_next = True
            result.append(char)
            i += 1
            continue

        if char == '"':
            in_string = not in_string
            result.append(char)
            i += 1
            continue

        if in_string:
            if char == '\n':
                result.append('\\n')
            elif char == '\r':
                result.append('\\r')
            elif char == '\t':
                result.append('\\t')
            else:
                result.append(char)
        else:
            result.append(char)

        i += 1

    return ''.join(result)


def repair_truncated_json(json_str: str) -> str:
    """Best-effort repair for truncated JSON by closing strings/braces/brackets.

    This is intentionally conservative: it only tries to recover outputs that
    are structurally under-closed at the end, which is a common failure mode in
    model-generated tool arguments.
    """
    s = fix_json_newlines(json_str)
    result = []
    stack = []
    in_string = False
    escape_next = False

    for char in s:
        result.append(char)

        if escape_next:
            escape_next = False
            continue

        if char == "\\":
            escape_next = True
            continue

        if char == '"':
            in_string = not in_string
            continue

        if in_string:
            continue

        if char == "{":
            stack.append("}")
        elif char == "[":
            stack.append("]")
        elif char in "}]":
            if stack and stack[-1] == char:
                stack.pop()

    if in_string:
        result.append('"')

    while stack:
        result.append(stack.pop())

    return "".join(result)


# ---------------------------------------------------------------------------
# Thinking
# ---------------------------------------------------------------------------
# Only a reply's answer counts. A tool call inside thinking is a draft the model
# may still drop, so it must never run. Where the tags leave open whether a call
# was drafted, it is not read: a call that is missed costs less than a wrong one
# that runs.

# One (open, close) pair per way models mark thinking in plain text.
_TAG_PAIRS = (
    (r"<think(?:\s[^<>]*)?>", r"</think\s*>"),
    (r"<thinking(?:\s[^<>]*)?>", r"</thinking\s*>"),
    (r"<thought(?:\s[^<>]*)?>", r"</thought\s*>"),
    (r"<reasoning(?:\s[^<>]*)?>", r"</reasoning\s*>"),
    (r"<seed:think>", r"</seed:think\s*>"),
    (r"\[THINK\]", r"\[/THINK\]"),
    (r"<\|channel>thought\b", r"<channel\|>"),
)
_ANY_OPENING = "|".join(opening for opening, _ in _TAG_PAIRS)
_ANY_CLOSING = "|".join(closing for _, closing in _TAG_PAIRS)
_TAG_OR_CALL = re.compile(
    "|".join(
        f"(?P<open{index}>{opening})|(?P<close{index}>{closing})"
        for index, (opening, closing) in enumerate(_TAG_PAIRS)
    )
    + r"|(?P<call><tool_call>|<\|tool_call>|\[TOOL_CALLS\]|tool_call:)"
    + r"|(?P<end></tool_call>|<tool_call\|>)",
    re.IGNORECASE,
)
_CLOSING = re.compile(_ANY_CLOSING, re.IGNORECASE)
_OPEN_AT_END = re.compile(rf"(?:{_ANY_OPENING})\s*\Z", re.IGNORECASE)
_OPEN_AT_START = re.compile(rf"\s*(?:{_ANY_OPENING})", re.IGNORECASE)
_BEFORE_JSON = re.compile(r"\s*(?:\w+\s*\n\s*arguments:\s*)?(?=[\[{])")
# A call marker that really starts a call, unlike one that is only mentioned.
_CALL_BODY = re.compile(r"\s*(?:[\[{]|<function=|call:|\w+\s*\n\s*arguments:)", re.IGNORECASE)
_NATIVE_BODY = re.compile(r"\s*<function=", re.IGNORECASE)
_JSON = json.JSONDecoder(strict=False)
# Quotation marks whose two halves differ. »…« is left out: it can't be told
# from the gap between two «…» quotes.
_QUOTE_PAIRS = frozenset(
    [("“", "”"), ("„", "“"), ("„", "”"), ("‘", "’"), ("‚", "‘"),
     ("«", "»"), ("‹", "›"), ("「", "」"), ("『", "』")]
)
_ANY_STRAIGHT_QUOTE = re.compile("`+|\"|'")
_STRAIGHT_QUOTE = re.compile("(?:`+|\"|')\\Z")
_STRAIGHT_QUOTE_AFTER = re.compile("`+|.", re.DOTALL)


@dataclass(frozen=True)
class SplitReply:
    """A text reply, split into thinking and answer."""

    thinking: str
    answer: str
    # The part of the answer that is certainly not thinking. Tool calls may be
    # read from here only.
    callable_text: str
    # The end of ``thinking`` that has no closing tag.
    unclosed: str = ""
    # Whether the reply has any thinking tag, also around nothing.
    has_tags: bool = False

    @property
    def calls_in_unclosed(self) -> bool:
        """Whether a call was started in thinking that never closes."""
        return any(
            _CALL_BODY.match(self.unclosed, match.end())
            for match in _TAG_OR_CALL.finditer(self.unclosed)
            if match.lastgroup == "call"
        )


def split_thinking(text: str) -> SplitReply:
    """Split a reply at its thinking tags.

    - Thinking that never closes runs to the end of the reply.
    - A closing tag with no opening one ends thinking that the prompt opened,
      so everything before it is thinking. The reply alone can't prove this:
      where the prompt is known, use :func:`reply_after_prompt` first.
    - Any later closing tag without an opening one is a stray. The text before
      it stays in the answer, but calls are only read from the text after it.
    - Tags inside the JSON of a complete call in the answer are just data.
    - A tag in quotes or backticks is only mentioned, so it splits nothing. It
      still leaves open where thinking ends, so no call is read after an opening
      one inside thinking, or before a closing one when no real tag came first.
    """
    text = text or ""
    answer: List[str] = []
    thinking: List[str] = []
    callable_parts: List[str] = []
    certain = True
    inside: Optional[str] = None  # number of the tag pair we are inside of
    seen_tag = False
    # The latest call in the answer has no end so far. ``begun_call`` is only
    # set when the marker is followed by the start of a call.
    open_call = begun_call = False
    # The native format escapes nothing: a tag after such a call may be its data.
    native_call = False
    start = callable_start = position = 0

    while match := _TAG_OR_CALL.search(text, position):
        kind = match.lastgroup or ""
        position = match.end()
        quoted = kind.startswith(("open", "close")) and _is_quoted(text, match)
        if quoted and kind.startswith("open"):
            certain = certain and kind[len("open"):] != inside
            continue
        if quoted and (inside is not None or seen_tag):
            continue
        if kind == "call":
            end = json_end(text, position)
            if end is not None:
                # In a call that may itself be drafted, a closing tag can be
                # data or the end of the thinking.
                if (inside is not None or not seen_tag) and _CLOSING.search(text, position, end):
                    certain = False
                position = end
            elif inside is None:
                open_call = True
                begun_call = begun_call or _CALL_BODY.match(text, position) is not None
                native_call = native_call or _NATIVE_BODY.match(text, position) is not None
        elif kind == "end":
            open_call = begun_call = False
        elif kind.startswith("open"):
            if inside is None:
                # A call that thinking interrupts must not be glued together.
                certain = certain and not open_call and not native_call
                answer.append(text[start:match.start()])
                callable_parts.append(text[callable_start:match.start()])
                inside, seen_tag, start = kind[len("open"):], True, position
            elif kind[len("open"):] == inside:
                # Nested or only mentioned? Then one closing tag may not be enough.
                certain = False
        elif inside is None:
            # The tag may be data of the call it stands in.
            certain = certain and not begun_call
            if native_call:
                before = text[:match.start()].lower()
                certain = certain and not seen_tag and before.count("<function=") == before.count("</function>")
            callable_parts = []
            callable_start = position
            if not seen_tag and not quoted:
                thinking.append(text[start:match.start()])
                seen_tag, start = True, position
            open_call = begun_call = False
        elif kind[len("close"):] == inside:
            thinking.append(text[start:match.start()])
            inside = None
            start = callable_start = position

    if inside is None:
        answer.append(text[start:])
        callable_parts.append(text[callable_start:])
    else:
        thinking.append(text[start:])
    return SplitReply(
        thinking=_join(thinking),
        answer=_join(answer),
        callable_text=_join(callable_parts) if certain else "",
        unclosed="" if inside is None else text[start:],
        has_tags=seen_tag,
    )


def _is_quoted(text: str, tag: "re.Match[str]") -> bool:
    before = text[text.rfind("\n", 0, tag.start()) + 1:tag.start()]
    after = text[tag.end():]
    if (before[-1:], after[:1]) in _QUOTE_PAIRS:
        return True
    mark = _STRAIGHT_QUOTE.search(before)
    if mark is None or _STRAIGHT_QUOTE_AFTER.match(after + " ")[0] != mark[0]:
        return False
    # The mark must open a quote. In 'a'</think>'b' it ends one.
    previous = before[:mark.start()][-1:]
    if not previous or previous.isspace() or previous in "([{/":
        return True
    # Some scripts put no space before a quote. There, only an odd one opens it.
    return not previous.isascii() and _ANY_STRAIGHT_QUOTE.findall(before).count(mark[0]) % 2 == 1


def reply_after_prompt(prompt: str, reply: str) -> str:
    """The reply, made readable without the prompt it follows.

    Some chat templates end the prompt with an open thinking tag. That tag is
    put back in front: without it, a reply cut off while thinking looks like an
    answer. When the prompt opened no thinking but the reply closes some, an
    empty block in front marks that closing tag as a stray one.
    """
    opened = _OPEN_AT_END.search(prompt or "")
    if opened is not None:
        repeated = reply.lstrip().lower().startswith(opened.group(0).strip().lower())
        return reply if repeated else opened.group(0) + reply
    if _CLOSING.search(reply) and not _OPEN_AT_START.match(reply):
        return "<think></think>" + reply
    return reply


def json_end(text: str, position: int) -> Optional[int]:
    """Where the JSON right after a call marker ends, or ``None`` if there is none."""
    before = _BEFORE_JSON.match(text, position)
    if before is None:
        return None
    try:
        return _JSON.raw_decode(text, before.end())[1]
    except (ValueError, RecursionError):
        return None


def _join(parts: List[str]) -> str:
    # On separate lines, so two halves can never add up to a new call marker.
    return "\n".join(part for part in parts if part.strip())
