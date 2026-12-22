"""SynthChat Try Rows - which tries may become training rows.

Location: SynthChat/try_rows.py
Purpose: A retry that passed trains as if it had been the first try: the
         original conversation and the new answer, nothing else. A failed try
         is never a normal row, and an answer that talks about its guidance or
         an earlier attempt is refused.
Usage: Called by scripts/project_rollout_datasets.py for every rollout.
"""

import json
import re
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

# An answer written as a first answer has no reason to say these.
STRONG_PATTERNS = (
    r"\b(?:previous|earlier|last|first|prior) (?:attempt|try|answer|reply|response|draft)\b",
    r"\b(?:updated|corrected|revised|improved|new|fixed) (?:answer|reply|response)\b",
    r"\b(?:the|this|your|that) (?:guidance|feedback|reviewer|judge|rubric)\b",
    r"\b(?:guidance|feedback|instructions?) (?:says?|said|tells?|told|asks?|asked|mentions?|wants?|notes?)\b",
    r"\bas (?:you )?(?:pointed out|corrected|flagged)\b",
)
# These are fine when the person asked for a change. Each has the words that,
# in the person's own messages, make it an ordinary thing to say.
SOFT_PATTERNS = (
    (r"\bthis time\b", ("this time", "again", "last time", "retry", "redo")),
    (
        r"\bI(?:'ve| have)?(?: now| also)? (?:fixed|corrected|revised|updated|amended)\b",
        ("fix", "correct", "revis", "updat", "amend", "chang", "edit", "wrong", "mistake"),
    ),
    (r"\bnow (?:includes?|covers?|correct(?:ly)?|fixed|complete)\b", ("add", "includ", "fix", "correct", "updat", "chang", "cover")),
    (r"\b(?:sorry|apologi[sz]e|my apologies|apologies)\b", ("sorry", "wrong", "mistake", "complain", "error")),
)
# Trace kinds of a user message that the person wrote (a plain conversation has none).
_PERSON_KINDS = (None, "prompt_message", "history_user")
# This many words in a row from the guidance, that the conversation does not have, is a copy.
COPIED_WORDS = 6


def try_info(metadata: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """``metadata.tries``, or None for a scenario that allows one try."""
    tries = metadata.get("tries")
    return tries if isinstance(tries, dict) else None


def try_link(metadata: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """What a training row's metadata keeps: which try it was and the id of the one before."""
    tries = try_info(metadata)
    return None if tries is None else {key: tries.get(key) for key in ("id", "number", "previous_id")}


def failed_tries(row: Dict[str, Any]) -> Iterator[Dict[str, Any]]:
    """The earlier tries of a rollout, as the rollouts they were."""
    for attempt in (try_info(row.get("metadata") or {}) or {}).get("attempts") or []:
        if isinstance(attempt.get("example"), dict):
            example = dict(attempt["example"])
            example["metadata"] = {
                **(example.get("metadata") or {}),
                "tries": {key: attempt.get(key) for key in ("id", "number", "previous_id", "verdict")},
            }
            yield example


def retry_leaks(row: Dict[str, Any], extra_patterns: Sequence[str] = ()) -> List[Dict[str, str]]:
    """Places where a guided retry gives itself away: ``{"where", "text"}`` each, empty when clean.

    Looks at everything the model wrote and could be trained on: replies,
    reasoning and tool arguments, saved documents included.
    """
    tries = try_info(row.get("metadata") or {})
    current = ((tries or {}).get("attempts") or [{}])[-1]
    guidance = current.get("guidance")
    if not guidance:
        return []
    written = list(_written(row))
    shown = [_text(entry.get("content")) for entry in _entries(row) if entry.get("role") != "assistant"]
    shown_text = " ".join(shown).lower()
    asked = " ".join(
        _text(entry.get("content"))
        for entry in _entries(row)
        if entry.get("role") == "user" and entry.get("kind") in _PERSON_KINDS
    ).lower()

    def excused(found: str) -> bool:
        """The conversation says it too, or the person asked in those words."""
        words = re.findall(r"\w{4,}", found.lower())
        return found.lower() in shown_text or (bool(words) and all(word.rstrip("s")[:5] in asked for word in words))

    patterns = [(pattern, excused) for pattern in STRONG_PATTERNS]
    patterns += [(pattern, lambda _: False) for pattern in extra_patterns]
    patterns += [
        (pattern, lambda _: False) for pattern, excuses in SOFT_PATTERNS if not any(word in asked for word in excuses)
    ]
    copied = _runs(guidance).difference(*(_runs(text) for text in shown))
    leaks = []
    for where, text in written:
        for pattern, is_fine in patterns:
            for match in re.finditer(pattern, text.replace("\u2019", "'"), re.IGNORECASE):
                if not is_fine(match.group(0)):
                    leaks.append({"where": where, "text": match.group(0)})
                    break
        repeated = sorted(_runs(text) & copied)
        if repeated:
            leaks.append({"where": where, "text": " ".join(repeated[0])})
    return leaks


def _entries(row: Dict[str, Any]) -> List[Dict[str, Any]]:
    trace = row.get("conversation_trace") or row.get("conversations") or []
    return [entry for entry in trace if isinstance(entry, dict)]


def _written(row: Dict[str, Any]) -> Iterator[Tuple[str, str]]:
    for entry in _entries(row):
        if entry.get("role") != "assistant" or str(entry.get("kind") or "").startswith("history_"):
            continue
        message = entry["raw"] if isinstance(entry.get("raw"), dict) else entry
        yield "reply", _text(message.get("content"))
        yield "reasoning", _text(message.get("reasoning_content"))
        for call in message.get("tool_calls") or []:
            function = (call.get("function") if isinstance(call, dict) else None) or {}
            yield f"arguments of {function.get('name')}", _argument_text(function.get("arguments"))


def _argument_text(arguments: Any) -> str:
    """Every text in a call's arguments, unescaped, so a document reads as it was saved."""
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except json.JSONDecodeError:
            return arguments
    if isinstance(arguments, dict):
        return "\n".join(_argument_text(value) for value in arguments.values())
    if isinstance(arguments, list):
        return "\n".join(_argument_text(value) for value in arguments)
    return arguments if isinstance(arguments, str) else ""


def _text(value: Any) -> str:
    return value if isinstance(value, str) else ""


def _runs(text: str) -> set:
    words = re.findall(r"\w+", text.lower())
    return {tuple(words[start : start + COPIED_WORDS]) for start in range(len(words) - COPIED_WORDS + 1)}
