"""Keep what a judge said when a call has to be retried."""

from __future__ import annotations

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
    the client kept on the exception (``raw_response``).
    """
    return {
        "client_index": client_index,
        "attempt": attempt,
        "provider": getattr(client, "provider_name", None),
        "model": getattr(client, "model_name", None),
        "error": str(error) or type(error).__name__,
        "raw_reply": raw_reply if raw_reply is not None else getattr(error, "raw_response", None),
    }
