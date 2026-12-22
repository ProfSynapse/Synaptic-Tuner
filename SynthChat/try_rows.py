"""SynthChat Try Rows - which tries may become training rows.

Location: SynthChat/try_rows.py
Purpose: A retry that passed trains as if it had been the first try: the
         original conversation and the new answer, nothing else. A failed try
         is never a normal row, and neither is a right answer that mentions
         the feedback it had.
Usage: Called by scripts/project_rollout_datasets.py for every rollout.
"""

from typing import Any, Dict, Iterator, List, Optional

from SynthChat.checks import FAIL, with_result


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


def left_out_reasons(metadata: Dict[str, Any]) -> List[str]:
    """Why the last try may not be a normal training row (empty when it may, or when only one try was allowed).

    ``metadata.tries.training`` settled this when the answer was judged.
    """
    tries = try_info(metadata)
    if tries is None:
        return []
    training = tries.get("training") or {}
    if training.get("allowed") is True:
        return []
    return list(training.get("reasons") or ["nothing says that it may be used"])


def had_feedback(metadata: Dict[str, Any]) -> bool:
    """Whether the last try had private feedback on an earlier one."""
    attempts = (try_info(metadata) or {}).get("attempts") or [{}]
    return attempts[-1].get("feedback_sent") is not None


def is_unjudged(metadata: Dict[str, Any]) -> bool:
    """Whether nobody could say if this rollout was good or bad.

    A judge gave no verdict that could be read, or a check could not run. A
    check that failed did find a mistake, whatever the final judge said.
    """
    for review in (metadata.get("stage_reviews") or {}).values():
        if not isinstance(review, dict) or with_result(review, FAIL):
            continue
        judge = review.get("judge") if isinstance(review.get("judge"), dict) else {}
        if review.get("unjudged") or judge.get("error"):
            return True
    return False
