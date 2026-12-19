"""Checks on an episode's final reply: grounded values and expected wording.

``ungrounded_values`` finds specific values in the reply (numbers, percents,
dates, times, quoted text, file names, URLs) that do not appear anywhere in the
episode's own messages and tool results, nor in the scenario's declared
worked-out values. Formats are normalised before comparing (``1,200`` and
``1200``, ``7:00`` and ``07:00``, ``May 3`` and ``2026-05-03`` share a form), and
each failure names the value. Names in prose are not checked here; leave them
to a judge.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable, List, Optional, Sequence, Set, Tuple

VALUE_KINDS: Tuple[str, ...] = ("url", "filename", "quote", "date", "time", "percent", "number")
# Session assertions that read the episode's final reply.
FINAL_TEXT_ASSERTION_TYPES = frozenset(
    {"final_text_contains_any", "final_text_not_contains_any", "final_text_grounded", "final_text_flags"}
)

_MONTHS = {
    name: index
    for index, names in enumerate(
        [
            ("january", "jan"), ("february", "feb"), ("march", "mar"), ("april", "apr"), ("may",),
            ("june", "jun"), ("july", "jul"), ("august", "aug"), ("september", "sep", "sept"),
            ("october", "oct"), ("november", "nov"), ("december", "dec"),
        ],
        start=1,
    )
    for name in names
}
_MONTH_WORD = "|".join(sorted(_MONTHS, key=len, reverse=True))

_PATTERNS = {
    "url": re.compile(r"https?://[^\s<>\"')\]]+", re.IGNORECASE),
    "filename": re.compile(r"\b[\w\-]+\.(?:md|txt|csv|json|ya?ml|pdf|docx?|xlsx?|pptx?|png|jpe?g|gif|svg|html?|py|js|ts)\b", re.IGNORECASE),
    "quote": re.compile(r"\"([^\"\n]{3,200})\"|\u201c([^\u201d\n]{3,200})\u201d"),
    # ISO date-times as tool output writes them: 2026-05-03T07:00:00Z.
    "datetime_iso": re.compile(
        r"\b(\d{4})-(\d{1,2})-(\d{1,2})[T ](\d{1,2}):(\d{2})(?::\d{2}(?:\.\d+)?)?(?:Z|[+-]\d{2}:?\d{2})?"
    ),
    "date_iso": re.compile(r"\b(\d{4})-(\d{1,2})-(\d{1,2})\b"),
    "date_words": re.compile(
        rf"\b(?:(\d{{1,2}})(?:st|nd|rd|th)?\s+({_MONTH_WORD})\.?|({_MONTH_WORD})\.?\s+(\d{{1,2}})(?:st|nd|rd|th)?)(?:,?\s+(\d{{4}}))?\b",
        re.IGNORECASE,
    ),
    "time": re.compile(r"\b(\d{1,2}):(\d{2})\s*(am|pm)?\b|\b(\d{1,2})\s*(am|pm)\b", re.IGNORECASE),
    "percent": re.compile(r"(?<![\w.])(\d+(?:\.\d+)?)\s?%"),
    # A numbered-list marker at the start of a line ("1. Tomato") is not a value.
    "list_marker": re.compile(r"(?m)^[ \t]*\d+[.)](?=\s)"),
    # In the reply, a number standing on its own (not part of an id like
    # bed-2): grouped thousands, a negative number after a space, or plain.
    "number_strict": re.compile(
        r"(?<![\w.\-/:#])\d{1,3}(?:,\d{3})+(?:\.\d+)?(?![\w\-/:]|\.\d|,\d)"
        r"|(?:(?<=[\s(\[])|^)-\d+(?:\.\d+)?(?![\w\-/:]|\.\d|,\d)"
        r"|(?<![\w.\-/:#,])\d+(?:\.\d+)?(?![\w\-/:]|\.\d|,\d)"
    ),
    # In the sources, any number counts as grounding: grouped thousands,
    # signed and plain runs (so [10,20] gives 10 and 20, not 1020).
    "number_loose": re.compile(
        r"\d{1,3}(?:,\d{3})+(?:\.\d+)?(?!\d)|(?<![\w.])-\d+(?:\.\d+)?|\d+(?:\.\d+)?"
    ),
}


@dataclass(frozen=True)
class Value:
    kind: str
    text: str
    normal: str


def _number(text: str) -> str:
    cleaned = text.replace(",", "")
    try:
        value = float(cleaned)
    except ValueError:
        return cleaned
    return str(int(value)) if value == int(value) else repr(value).rstrip("0").rstrip(".")


def _time(hour: str, minute: str, meridiem: Optional[str]) -> str:
    h = int(hour)
    if meridiem:
        meridiem = meridiem.lower()
        if meridiem == "pm" and h < 12:
            h += 12
        if meridiem == "am" and h == 12:
            h = 0
    return f"{h:02d}:{int(minute):02d}"


def _mask(text: str, spans: List[Tuple[int, int]]) -> str:
    chars = list(text)
    for start, end in spans:
        for index in range(start, end):
            chars[index] = " "
    return "".join(chars)


def extract_values(
    text: str,
    kinds: Iterable[str] = VALUE_KINDS,
    *,
    loose_numbers: bool = False,
    mask_quotes: bool = True,
) -> List[Value]:
    """Specific values in ``text``; structured kinds are taken first and masked out.

    ``mask_quotes=False`` keeps values inside quotes visible to the later
    kinds, as sources need (JSON tool results quote every string).
    """
    wanted = set(kinds)
    values: List[Value] = []
    spans: List[Tuple[int, int]] = []

    def take(kind: str, match: re.Match, normal: str) -> None:
        spans.append(match.span())
        if kind in wanted:
            values.append(Value(kind, match.group(0), normal))

    for match in _PATTERNS["url"].finditer(text):
        take("url", match, match.group(0).rstrip(".,;").lower())
    masked = _mask(text, spans)
    for match in _PATTERNS["filename"].finditer(masked):
        take("filename", match, match.group(0).lower())
    masked = _mask(text, spans)
    for match in _PATTERNS["quote"].finditer(masked):
        quoted = match.group(1) or match.group(2)
        if mask_quotes:
            take("quote", match, " ".join(quoted.split()).lower())
        elif "quote" in wanted:
            values.append(Value("quote", match.group(0), " ".join(quoted.split()).lower()))
    masked = _mask(text, spans)
    for match in _PATTERNS["datetime_iso"].finditer(masked):
        year, month, day, hour, minute = match.groups()
        spans.append(match.span())
        if "date" in wanted:
            values.append(Value("date", match.group(0), f"{int(year):04d}-{int(month):02d}-{int(day):02d}"))
        if "time" in wanted:
            values.append(Value("time", match.group(0), _time(hour, minute, None)))
    masked = _mask(text, spans)
    for match in _PATTERNS["date_iso"].finditer(masked):
        year, month, day = match.groups()
        take("date", match, f"{int(year):04d}-{int(month):02d}-{int(day):02d}")
    masked = _mask(text, spans)
    for match in _PATTERNS["date_words"].finditer(masked):
        day = match.group(1) or match.group(4)
        month = _MONTHS[(match.group(2) or match.group(3)).lower().rstrip(".")]
        year = match.group(5)
        normal = f"{month:02d}-{int(day):02d}" if year is None else f"{int(year):04d}-{month:02d}-{int(day):02d}"
        take("date", match, normal)
    masked = _mask(text, spans)
    for match in _PATTERNS["time"].finditer(masked):
        if match.group(1) is not None:
            normal = _time(match.group(1), match.group(2), match.group(3))
        else:
            normal = _time(match.group(4), "0", match.group(5))
        take("time", match, normal)
    masked = _mask(text, spans)
    for match in _PATTERNS["percent"].finditer(masked):
        take("percent", match, _number(match.group(1)))
    for match in _PATTERNS["list_marker"].finditer(_mask(text, spans)):
        spans.append(match.span())
    masked = _mask(text, spans)
    pattern = _PATTERNS["number_loose" if loose_numbers else "number_strict"]
    for match in pattern.finditer(masked):
        take("number", match, _number(match.group(0)))
    return values


def _grounding_set(texts: Sequence[str]) -> Set[Tuple[str, str]]:
    grounded: Set[Tuple[str, str]] = set()
    for text in texts:
        for value in extract_values(text or "", VALUE_KINDS, loose_numbers=True, mask_quotes=False):
            grounded.add((value.kind, value.normal))
            if value.kind == "percent":
                grounded.add(("number", value.normal))
            if value.kind == "date":
                # Dates match on month and day; a source without a year
                # grounds any year, one with a year only that year.
                grounded.add(("date_md", value.normal[-5:]))
                if len(value.normal) == 5:
                    grounded.add(("date_no_year", value.normal))
        # A quote or file name is grounded if its text appears anywhere.
    return grounded


def ungrounded_values(
    reply: str,
    sources: Sequence[str],
    *,
    kinds: Iterable[str] = VALUE_KINDS,
    allowed: Iterable[str] = (),
) -> List[Value]:
    """Values in ``reply`` that ``sources`` and ``allowed`` do not ground."""
    kinds = list(kinds)
    unknown = sorted(set(kinds) - set(VALUE_KINDS))
    if unknown:
        raise ValueError(f"unknown value kinds: {', '.join(unknown)} (allowed: {', '.join(VALUE_KINDS)})")
    grounded = _grounding_set(list(sources) + [str(item) for item in allowed])
    haystack = " ".join(" ".join((text or "").split()).lower() for text in list(sources) + [str(a) for a in allowed])
    missing: List[Value] = []
    for value in extract_values(reply or "", kinds):
        if value.kind in {"quote", "filename", "url"}:
            if value.normal in haystack:
                continue
        elif value.kind == "date":
            month_day = value.normal[-5:]
            if len(value.normal) == 5 and ("date_md", month_day) in grounded:
                continue
            if len(value.normal) > 5 and (("date", value.normal) in grounded or ("date_no_year", month_day) in grounded):
                continue
        elif (value.kind, value.normal) in grounded:
            continue
        elif value.kind == "number" and ("percent", value.normal) in grounded:
            continue
        missing.append(value)
    return missing


_THINK_BLOCK = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


def strip_reasoning(text: str) -> str:
    """The reply without the model's reasoning.

    Removes ``<think>...</think>`` blocks, and everything up to a closing
    ``</think>`` that has no opening tag (a Qwen-style generation prompt
    opens the block, so the completion starts inside it).
    """
    text = _THINK_BLOCK.sub("", text or "")
    closing = text.lower().rfind("</think>")
    if closing != -1:
        text = text[closing + len("</think>"):]
    return text


def contains_any(reply: str, texts: Sequence[str]) -> bool:
    folded = " ".join((reply or "").split()).lower()
    return any(" ".join(str(text).split()).lower() in folded for text in texts)


@dataclass(frozen=True)
class ReplyFlag:
    """A pattern reported when the final reply matches it; never a failure."""

    id: str
    pattern: "re.Pattern[str]"
    # Only replies of at most this many characters are checked (a heading on a short reply).
    max_chars: Optional[int] = None


def parse_reply_flags(raw: object) -> List[ReplyFlag]:
    """``flags``: a list of ``{id, pattern, ignore_case?, max_chars?}``; ``pattern`` is a Python regex."""
    if not isinstance(raw, list) or not raw:
        raise ValueError("flags must be a non-empty list of {id, pattern}")
    flags: List[ReplyFlag] = []
    for index, entry in enumerate(raw):
        if not isinstance(entry, dict):
            raise ValueError(f"flags[{index}] must be a mapping")
        unknown = sorted(set(entry) - {"id", "pattern", "ignore_case", "max_chars"})
        if unknown:
            raise ValueError(f"flags[{index}] has unknown keys: {', '.join(unknown)}")
        flag_id, pattern = entry.get("id"), entry.get("pattern")
        if not isinstance(flag_id, str) or not flag_id.strip() or not isinstance(pattern, str) or not pattern:
            raise ValueError(f"flags[{index}] needs an id and a pattern")
        max_chars = entry.get("max_chars")
        if max_chars is not None and (not isinstance(max_chars, int) or isinstance(max_chars, bool) or max_chars < 1):
            raise ValueError(f"flags[{index}].max_chars must be a positive integer")
        try:
            compiled = re.compile(pattern, re.IGNORECASE if entry.get("ignore_case") else 0)
        except re.error as exc:
            raise ValueError(f"flags[{index}].pattern is not a valid regex: {exc}") from None
        flags.append(ReplyFlag(flag_id.strip(), compiled, max_chars))
    return flags


def reply_flags(reply: str, flags: Sequence[ReplyFlag]) -> List[Tuple[str, str]]:
    """``(flag id, first matching text)`` for each flag the reply matches."""
    found: List[Tuple[str, str]] = []
    for flag in flags:
        if flag.max_chars is not None and len(reply or "") > flag.max_chars:
            continue
        match = flag.pattern.search(reply or "")
        if match is not None:
            found.append((flag.id, match.group(0)))
    return found

