"""Keep what a judge said when a call has to be retried."""

from __future__ import annotations

import json
from typing import Any, Dict, Optional


def failed_attempt(
    client: Any,
    *,
    client_index: int,
    attempt: int,
    error: Any,
    raw_reply: Optional[Any] = None,
) -> Dict[str, Any]:
    """One judge call that gave no readable verdict, with its reply when there was one.

    ``error`` is an exception or text. The reply is ``raw_reply``, or the text
    the client kept on the exception (``raw_response``). It is saved as text
    even when it was JSON, so rows with different replies load together.
    """
    reply = raw_reply if raw_reply is not None else getattr(error, "raw_response", None)
    if reply is not None and not isinstance(reply, str):
        reply = json.dumps(reply, ensure_ascii=False)
    return {
        "client_index": client_index,
        "attempt": attempt,
        "provider": getattr(client, "provider_name", None),
        "model": getattr(client, "model_name", None),
        "error": str(error) or type(error).__name__,
        "raw_reply": reply,
    }


def without_failed_attempts(environment_trace: Any) -> Any:
    """An episode's environment record as a prompt may show it.

    The unreadable replies of an in-loop judge are saved for a person. No later
    judge, improver or model may read them.
    """
    if not isinstance(environment_trace, dict) or not environment_trace.get("judge_trace"):
        return environment_trace
    trace = []
    for entry in environment_trace["judge_trace"]:
        entry = {key: value for key, value in entry.items() if key != "failed_attempts"}
        if isinstance(entry.get("metadata"), dict):
            entry["metadata"] = {key: value for key, value in entry["metadata"].items() if key != "failed_attempts"}
        trace.append(entry)
    return {**environment_trace, "judge_trace": trace}
