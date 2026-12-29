#!/usr/bin/env python3
"""Aggregate SynthChat rollout artifacts and project KTO/GRPO datasets."""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

# Ensure the repo root is importable so `shared.*` resolves when this script is
# run directly by path (the README-documented form), not just via `python -m`.
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from SynthChat.agentic.thinking import left_out_by_limit
from SynthChat.try_rows import failed_tries, had_feedback, is_unjudged, left_out_reasons, try_info, try_link
from shared.environments.history import (
    HISTORY_TRACE_KINDS,
    TRACE_HISTORY_ASSISTANT,
    TRACE_HISTORY_TOOL_CONTEXT,
    TRACE_HISTORY_TOOL_FEEDBACK,
    TRACE_HISTORY_TOOL_RESULT,
    TRACE_HISTORY_USER,
)
from shared.utilities import load_yaml
from shared.validation import FilterStats, RolloutFilterSet
from shared.flywheel.judge import judge_metadata_from_row

# Canonical projection-target names usable in a filter spec's ``applies_to``.
PROJECTION_TARGETS = ("sft", "grpo", "kto_positive", "kto_negative", "dpo")

# Default target set for a filter that omits ``applies_to``. Quality filters
# should apply to positive/GRPO/SFT projections but MUST NOT silently drop hard
# negatives — a researcher must explicitly list ``kto_negative`` to filter them.
DEFAULT_FILTER_TARGETS = ("sft", "grpo", "kto_positive", "dpo")


def _iter_records(paths: Iterable[Path]) -> Iterable[Tuple[Path, int, Dict[str, Any]]]:
    for path in paths:
        with path.open("r", encoding="utf-8") as handle:
            for line_index, line in enumerate(handle):
                if not line.strip():
                    continue
                row = json.loads(line)
                metadata = row.get("metadata")
                if not isinstance(metadata, dict):
                    continue
                yield path, line_index, row


def _first_message(conversations: List[Dict[str, Any]], role: str) -> Optional[str]:
    for message in conversations:
        if message.get("role") == role:
            content = message.get("content")
            if isinstance(content, str) and content.strip():
                return content.strip()
    return None


def _trace_message_content(turn: Dict[str, Any]) -> Optional[str]:
    content = turn.get("content")
    if isinstance(content, str) and content.strip():
        return content.strip()
    return None


def _trace_prompt_messages(
    trace: List[Dict[str, Any]],
    stop_index: int,
    prompt_context: str,
) -> List[Dict[str, str]]:
    messages: List[Dict[str, str]] = []
    for turn in trace[:stop_index]:
        role = turn.get("role")
        kind = turn.get("kind")
        content = _trace_message_content(turn)
        if role not in {"user", "assistant"} or not content:
            continue
        if role == "system":
            continue
        if kind in {"judge_feedback", "validation_feedback", "final_text_request"}:
            continue
        if prompt_context == "user_only" and kind not in {"prompt_message", TRACE_HISTORY_USER}:
            continue
        messages.append({"role": role, "content": content})
    return messages


def _assistant_tool_calls(turn: Dict[str, Any]) -> List[Dict[str, Any]]:
    raw = turn.get("raw") or {}
    tool_calls = raw.get("tool_calls") or []
    if not isinstance(tool_calls, list):
        return []
    return [call for call in tool_calls if isinstance(call, dict)]


def _tool_call_name_and_args(tool_call: Dict[str, Any]) -> Tuple[Optional[str], Optional[Dict[str, Any]]]:
    function = tool_call.get("function") or {}
    name = function.get("name")
    args_raw = function.get("arguments")
    if not isinstance(name, str) or not name.strip():
        return None, None
    if isinstance(args_raw, dict):
        return name.strip(), args_raw
    if isinstance(args_raw, str):
        try:
            parsed = json.loads(args_raw)
        except json.JSONDecodeError:
            return None, None
        if isinstance(parsed, dict):
            return name.strip(), parsed
    return None, None


def _stage_failures(metadata: Dict[str, Any]) -> List[str]:
    reviews = metadata.get("stage_reviews") or {}
    failures = []
    for stage, review in reviews.items():
        if isinstance(review, dict) and review.get("passed", True) is False:
            failures.append(stage)
    return sorted(failures)


def _issue_labels(metadata: Dict[str, Any]) -> List[str]:
    labels = (((metadata.get("labels") or {}).get("filter") or {}).get("issue_labels")) or []
    return [str(label) for label in labels if str(label).strip()]


def _kto_label(metadata: Dict[str, Any]) -> Optional[bool]:
    return (((metadata.get("labels") or {}).get("filter") or {}).get("kto_candidate_label"))


def _scenario_family(metadata: Dict[str, Any]) -> str:
    derivation = metadata.get("derivation_summary") or {}
    family = derivation.get("task_family_kind")
    if isinstance(family, str) and family.strip():
        return family.strip()
    return str(metadata.get("scenario") or "unknown")


def _build_canonical_row(path: Path, row: Dict[str, Any]) -> Dict[str, Any]:
    canonical = dict(row)
    metadata = dict(canonical.get("metadata") or {})
    metadata["aggregate_source_artifact"] = path.name
    canonical["metadata"] = metadata
    return canonical


def _attach_judge_metadata(projected: Dict[str, Any], source: Dict[str, Any]) -> Dict[str, Any]:
    judge = judge_metadata_from_row(source)
    if not judge:
        return projected
    metadata = dict(projected.get("metadata") or {})
    metadata["judge"] = judge
    projected["metadata"] = metadata
    return projected


def _failed_stages(metadata: Dict[str, Any]) -> List[str]:
    """Every stage that generation said failed, also one without a review or an environment result of its own.

    A reply cut off at the token limit on the last step is such a failure: the
    environment has passed by then, and no review looks at it.
    """
    failed = ((metadata.get("labels") or {}).get("filter") or {}).get("stage_failures") or []
    return sorted({str(stage) for stage in failed} | set(_stage_failures(metadata)))


def _is_quality_positive(metadata: Dict[str, Any]) -> bool:
    environment = metadata.get("environment") or {}
    return bool(environment.get("passed")) and not _failed_stages(metadata)


def _is_meaningful_negative(metadata: Dict[str, Any]) -> bool:
    environment = metadata.get("environment") or {}
    if environment.get("passed") is not False:
        return False
    stop_reason = ((environment.get("episode_trace") or {}).get("stop_reason")) or ""
    if stop_reason not in {"max_tool_steps_exceeded", "text_response_before_completion"}:
        return False
    blocked_stages = {"environment_generation", "system_generation", "user_generation", "assistant_generation"}
    if blocked_stages.intersection(_stage_failures(metadata)):
        return False
    return True


def _passes_filters(
    row: Dict[str, Any],
    target: str,
    filter_set: Optional[RolloutFilterSet],
    stats: Optional[FilterStats],
) -> bool:
    """Apply the configured filter set to ``row`` for one projection target.

    Returns True when the record passes (or when no filters are configured).
    Records the decision into ``stats`` for the per-target/per-filter breakdown.
    The record is evaluated as-is so filters can address any field via dot-path
    (e.g. ``metadata.environment.episode_trace.total_turns``).
    """
    if filter_set is None or filter_set.is_empty:
        return True
    decision = filter_set.apply(row, target)
    if stats is not None:
        stats.record(target, filter_set, decision)
    return decision.passed


# Trace turn kinds that are NOT part of the trainable transcript. Mirrors the
# exclusions in _trace_prompt_messages: judge/validation feedback and the
# final-text request are environment scaffolding, not model training signal.
_SFT_DROP_KINDS = {"judge_feedback", "validation_feedback", "final_text_request"}

# SFT transcript modes. ``tool_role`` (default) re-tags tool results as
# ``tool`` messages and drops the final-text request. ``rollout`` emits the
# messages exactly as the environment loop showed them to the model, which is
# also what an env-GRPO rollout shows: tool results and environment context
# (for example loaded tool schemas) as the same user messages, and the
# final-text request kept. Only teacher scaffolding is dropped: judge feedback,
# validation feedback and the assistant turns that failed validation.
SFT_TRANSCRIPT_TOOL_ROLE = "tool_role"
SFT_TRANSCRIPT_ROLLOUT = "rollout"
SFT_TRANSCRIPTS = (SFT_TRANSCRIPT_TOOL_ROLE, SFT_TRANSCRIPT_ROLLOUT)
_ROLLOUT_DROP_KINDS = {"judge_feedback", "validation_feedback"}

# Tool-loading episodes: an assistant turn whose recorded tool-loading events
# include anything other than a clean ``load`` (wrong_group, needless_load,
# call_before_load, wrong_arguments, unknown_group, unknown_tool) is a mistake.
# Such episodes can still pass the environment, because those outcomes are
# warnings or recoverable errors. Mistaken turns are never supervised targets;
# per-turn rows keep them as context so the model learns to recover.
_CLEAN_TOOL_LOADING_KINDS = {"load"}


def _tool_loading_mistake_turns(trace: List[Any]) -> set:
    """Assistant turn indexes whose tool-loading events include a mistake."""
    mistakes = set()
    for turn in trace:
        if not isinstance(turn, dict) or turn.get("kind") != "assistant_response":
            continue
        events = turn.get("tool_loading_events") or []
        if any(isinstance(event, dict) and event.get("kind") not in _CLEAN_TOOL_LOADING_KINDS for event in events):
            mistakes.add(turn.get("turn_index"))
    return mistakes


def _tool_lists_by_turn(trace: List[Any]) -> Dict[Any, List[Dict[str, Any]]]:
    """Tool list in force at each assistant turn (tool_loading delivery: tool_list)."""
    return {
        turn.get("turn_index"): turn["tools"]
        for turn in trace
        if isinstance(turn, dict) and turn.get("kind") == "assistant_response" and isinstance(turn.get("tools"), list)
    }


def _tools_column(tools: List[Dict[str, Any]]) -> str:
    """The per-row ``tools`` column: JSON text, so Arrow never merges or pads the schemas."""
    return json.dumps(tools, ensure_ascii=False)


def _init_tool_loading_stats(stats: Optional[Dict[str, int]]) -> None:
    if stats is not None:
        stats.setdefault("skipped_turns", 0)
        stats.setdefault("dropped_episodes", 0)


def _count(stats: Optional[Dict[str, int]], key: str, amount: int = 1) -> None:
    if stats is not None:
        stats[key] = stats.get(key, 0) + amount
_ROLLOUT_USER_KINDS = {
    "tool_feedback",
    "tool_context",
    "final_text_request",
    TRACE_HISTORY_TOOL_FEEDBACK,
    TRACE_HISTORY_TOOL_CONTEXT,
}


def _has_history(row: Dict[str, Any]) -> bool:
    """True for a mid-conversation episode (scripted earlier turns replayed first)."""
    trace = row.get("conversation_trace") or []
    return isinstance(trace, list) and any(
        isinstance(turn, dict) and turn.get("kind") in HISTORY_TRACE_KINDS for turn in trace
    )


def _history_message(turn: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """An earlier (replayed) assistant turn as context: structured, never a target."""
    raw = turn.get("raw") or {}
    content = raw.get("content")
    content = content if isinstance(content, str) and content else None
    tool_calls = [call for call in (raw.get("tool_calls") or []) if isinstance(call, dict)]
    if content is None and not tool_calls:
        return None
    message: Dict[str, Any] = {"role": "assistant", "content": content}
    if tool_calls:
        message["tool_calls"] = tool_calls
    return message


def _trace_assistant_content(turn: Dict[str, Any]) -> Optional[str]:
    """Authoritative assistant text for an assistant_response turn.

    Reads ``turn["raw"]["content"]`` (the real model content: a string for text
    turns, ``None`` for pure tool-call turns). The top-level ``turn["content"]``
    is a human-readable display repr (e.g. "Tool calls: [...]") and MUST NOT be
    used as training content. If the trace carries separate reasoning/thinking
    content, it is wrapped in <thinking>...</thinking> to match the thinking
    datasets — only when such a field actually exists in the trace.
    """
    raw = turn.get("raw") or {}
    content = raw.get("content")
    text = content.strip() if isinstance(content, str) and content.strip() else None

    reasoning = raw.get("reasoning") or raw.get("thinking")
    if isinstance(reasoning, str) and reasoning.strip():
        thinking_block = f"<thinking>{reasoning.strip()}</thinking>"
        return f"{thinking_block}\n\n{text}" if text else thinking_block
    return text


def _trace_conversation(
    trace: List[Any],
    transcript: str = SFT_TRANSCRIPT_TOOL_ROLE,
) -> Tuple[List[Dict[str, Any]], Dict[int, int], bool, bool]:
    """Reconstruct the trainable transcript from ``conversation_trace``.

    ``transcript`` selects the mode (see ``SFT_TRANSCRIPTS``).

    Returns ``(conversations, assistant_positions, has_user, has_assistant)`` where
    ``assistant_positions`` maps each assistant turn_index to its position in
    ``conversations``. Scaffolding turns are dropped; tool results become
    ``tool``-role messages.
    """
    if _tool_lists_by_turn(trace):
        # tool_list delivery: native messages, whatever the transcript mode.
        return _native_trace_conversation(trace)
    if transcript == SFT_TRANSCRIPT_ROLLOUT:
        return _rollout_trace_conversation(trace)
    if transcript != SFT_TRANSCRIPT_TOOL_ROLE:
        raise ValueError(f"Unknown SFT transcript mode: {transcript!r} (expected one of {SFT_TRANSCRIPTS})")

    conversations: List[Dict[str, Any]] = []
    assistant_positions: Dict[int, int] = {}
    has_user = False
    has_assistant = False

    for turn in trace:
        if not isinstance(turn, dict):
            continue
        role = turn.get("role")
        kind = turn.get("kind")

        # Drop non-training scaffolding turns (judge/validation feedback, the
        # final-text request). Mirrors _trace_prompt_messages exclusions.
        if kind in _SFT_DROP_KINDS:
            continue

        if kind == "assistant_response":
            content = _trace_assistant_content(turn)
            tool_calls = _assistant_tool_calls(turn)
            if content is None and not tool_calls:
                # Degenerate empty assistant turn — skip it.
                continue
            message: Dict[str, Any] = {"role": "assistant", "content": content}
            if tool_calls:
                message["tool_calls"] = tool_calls
            if isinstance(turn.get("turn_index"), int):
                assistant_positions[turn["turn_index"]] = len(conversations)
            conversations.append(message)
            has_assistant = True
            continue

        # Replayed earlier turns of a mid-conversation episode: context only,
        # never in assistant_positions, so never a training target.
        if kind == TRACE_HISTORY_ASSISTANT:
            message = _history_message(turn)
            if message is not None:
                conversations.append(message)
            continue

        # Tool results surface in the trace as user turns tagged
        # kind == "tool_feedback"; re-tag them as canonical tool-role messages.
        if kind in {"tool_feedback", TRACE_HISTORY_TOOL_FEEDBACK}:
            content = _trace_message_content(turn)
            if content is None:
                continue
            conversations.append({"role": "tool", "content": content})
            continue

        if role == "system":
            content = _trace_message_content(turn)
            if content is None:
                continue
            conversations.append({"role": "system", "content": content})
            continue

        if role == "user":
            content = _trace_message_content(turn)
            if content is None:
                continue
            conversations.append({"role": "user", "content": content})
            has_user = True
            continue

        # Unknown role/kind — drop conservatively (no silent inclusion).

    return conversations, assistant_positions, has_user, has_assistant


def _rollout_trace_conversation(trace: List[Any]) -> Tuple[List[Dict[str, Any]], Dict[int, int], bool, bool]:
    """The transcript exactly as the environment loop showed it to the model.

    Message text is copied verbatim (no stripping or re-tagging) so a chat
    template renders the same tokens an env-GRPO rollout conditions on.
    """
    rejected_turns = {
        turn.get("turn_index")
        for turn in trace
        if isinstance(turn, dict) and turn.get("kind") == "validation_feedback"
    }
    conversations: List[Dict[str, Any]] = []
    assistant_positions: Dict[int, int] = {}
    has_user = False
    has_assistant = False
    for turn in trace:
        if not isinstance(turn, dict):
            continue
        kind = turn.get("kind")
        role = turn.get("role")
        if kind in _ROLLOUT_DROP_KINDS:
            continue
        if kind == "assistant_response":
            if turn.get("turn_index") in rejected_turns:
                continue
            content = _trace_assistant_content(turn)
            tool_calls = _assistant_tool_calls(turn)
            if content is None and not tool_calls:
                continue
            message: Dict[str, Any] = {"role": "assistant", "content": content}
            if tool_calls:
                message["tool_calls"] = tool_calls
            if isinstance(turn.get("turn_index"), int):
                assistant_positions[turn["turn_index"]] = len(conversations)
            conversations.append(message)
            has_assistant = True
            continue
        if kind == TRACE_HISTORY_ASSISTANT:
            message = _history_message(turn)
            if message is not None:
                conversations.append(message)
            continue
        content = turn.get("content")
        if not isinstance(content, str) or not content:
            continue
        if kind in _ROLLOUT_USER_KINDS:
            role = "user"
        if role not in {"system", "user"}:
            continue
        conversations.append({"role": role, "content": content})
        has_user = has_user or role == "user"
    return conversations, assistant_positions, has_user, has_assistant


def _native_trace_conversation(trace: List[Any]) -> Tuple[List[Dict[str, Any]], Dict[int, int], bool, bool]:
    """Native chat messages of a tool_list episode, exactly as the model saw them.

    Assistant turns keep their ``tool_calls``; each result is a ``tool``
    message with its ``tool_call_id``. Teacher scaffolding (judge and
    validation feedback, turns that failed validation) is dropped.
    """
    rejected_turns = {
        turn.get("turn_index")
        for turn in trace
        if isinstance(turn, dict) and turn.get("kind") == "validation_feedback"
    }
    conversations: List[Dict[str, Any]] = []
    assistant_positions: Dict[int, int] = {}
    has_user = False
    has_assistant = False
    for turn in trace:
        if not isinstance(turn, dict):
            continue
        kind = turn.get("kind")
        if kind in _ROLLOUT_DROP_KINDS:
            continue
        if kind == "assistant_response":
            if turn.get("turn_index") in rejected_turns:
                continue
            raw = turn.get("raw") or {}
            content = raw.get("content") if isinstance(raw, dict) else None
            tool_calls = _assistant_tool_calls(turn)
            if not (isinstance(content, str) and content) and not tool_calls:
                continue
            message: Dict[str, Any] = {"role": "assistant", "content": content if isinstance(content, str) else None}
            if isinstance(raw, dict) and isinstance(raw.get("reasoning_content"), str):
                message["reasoning_content"] = raw["reasoning_content"]
            if tool_calls:
                message["tool_calls"] = [
                    {
                        "id": call.get("id"),
                        "type": call.get("type") or "function",
                        "function": {
                            "name": (call.get("function") or {}).get("name"),
                            "arguments": (call.get("function") or {}).get("arguments"),
                        },
                    }
                    for call in tool_calls
                ]
            if isinstance(turn.get("turn_index"), int):
                assistant_positions[turn["turn_index"]] = len(conversations)
            conversations.append(message)
            has_assistant = True
            continue
        if kind in {"tool_result", TRACE_HISTORY_TOOL_RESULT}:
            conversations.append({"role": "tool", "tool_call_id": turn.get("tool_call_id"), "content": turn.get("content")})
            continue
        if kind == TRACE_HISTORY_ASSISTANT:
            # Earlier turns of a mid-conversation start: context, never a target.
            message = _history_message(turn)
            if message is not None:
                conversations.append(message)
            continue
        role = turn.get("role")
        content = turn.get("content")
        if role in {"system", "user"} and isinstance(content, str) and content:
            conversations.append({"role": role, "content": content})
            has_user = has_user or role == "user"
    return conversations, assistant_positions, has_user, has_assistant


def _review_message(message: Any) -> Optional[Dict[str, Any]]:
    """Normalize a harness-review proposal into a trainable assistant message."""
    if not isinstance(message, dict):
        return None
    content = message.get("content")
    content = content.strip() if isinstance(content, str) and content.strip() else None
    tool_calls = [call for call in (message.get("tool_calls") or []) if isinstance(call, dict)]
    if content is None and not tool_calls:
        return None
    normalized: Dict[str, Any] = {"role": "assistant", "content": content}
    if tool_calls:
        normalized["tool_calls"] = tool_calls
    return normalized


def _context_only_lookup(turn, entry, results):
    """An external selector may attest that this exact batch was harmless.

    Tool semantics and success checks belong to the caller. Bind its ordered
    tool names to the trace and require a result for every call. Never target
    the flagged step, even with an attestation.
    """
    names = turn.get("context_only_tools")
    if not isinstance(names, list) or not names or turn.get("rejected") != [] or turn.get("failure"):
        return False
    raw = entry.get("raw") or {}
    calls = raw.get("tool_calls")
    if raw.get("content") or not isinstance(calls, list) or len(calls) != len(names):
        return False
    ids = []
    for name, call in zip(names, calls):
        if not isinstance(name, str) or not name or not isinstance(call, dict):
            return False
        func = call.get("function")
        if not isinstance(func, dict) or func.get("name") != name:
            return False
        uid = call.get("id")
        if not isinstance(uid, str) or not uid or uid in ids:
            return False
        ids.append(uid)
    return len(results) == len(ids) and ids == [r.get("tool_call_id") for r in results if r.get("content")]


def _native_targets(review, trace):
    """Restrict both projections to decisions before the first uncertain context."""
    turns = review.get("turns")
    if review.get("failed") is not False or not isinstance(turns, list):
        return {}
    entries = [t for t in trace if t.get("kind") == "assistant_response"]
    indices = [t.get("turn_index") for t in entries]
    if indices != list(range(1, len(turns) + 1)):
        return {}
    mistakes = _tool_loading_mistake_turns(trace)
    tools = _tool_lists_by_turn(trace)
    accepted = {}
    for i, turn in enumerate(turns, 1):
        if not isinstance(turn, dict) or turn.get("turn_index") != i or i in mistakes or i not in tools:
            break
        decision = turn.get("decision")
        rejects = turn.get("rejected")
        if decision == "FLAG":
            results = [t for t in trace if t.get("turn_index") == i and t.get("kind") == "tool_result"]
            if _context_only_lookup(turn, entries[i - 1], results):
                continue
            break
        if decision not in ("PASS", "REPLACE") or not isinstance(rejects, list):
            break
        if (decision == "REPLACE") != bool(rejects) or len(rejects) > 2:
            break
        accepted[i] = turn
    return accepted


def _action_key(message):
    # IDs and formatting differences are not different decisions.
    calls = []
    for call in message.get("tool_calls", []):
        function = call["function"]
        args = function["arguments"]
        calls.append((function["name"], json.loads(args) if isinstance(args, str) else args))
    return message.get("content"), calls


def _build_dpo_rows(
    path: Path,
    line_index: int,
    row: Dict[str, Any],
    filter_set: Optional[RolloutFilterSet] = None,
    stats: Optional[FilterStats] = None,
) -> List[Dict[str, Any]]:
    """Project harness-review replacements into DPO preference pairs.

    Each REPLACE decision in ``metadata.environment.harness_review`` pairs the
    executed correction (chosen) with the student's unexecuted proposal
    (rejected) at the same student-visible state. Pairs whose replacement was
    flagged for reviewer-voice reasoning, or whose proposal is empty, are
    skipped. Only quality-positive rollouts are projected.
    """
    metadata = row.get("metadata") or {}
    if had_feedback(metadata):
        # A proposal that was replaced is in no transcript, so no judge has
        # looked whether it mentions the feedback. Neither side is used.
        return []
    review = ((metadata.get("environment") or {}).get("harness_review")) or {}
    turns = review.get("turns") if isinstance(review, dict) else None
    if not turns or not _is_quality_positive(metadata):
        return []
    if not _passes_filters(row, "dpo", filter_set, stats):
        return []
    trace = row.get("conversation_trace") or []
    if not isinstance(trace, list):
        return []
    conversations, assistant_positions, _, _ = _trace_conversation(trace)

    rows: List[Dict[str, Any]] = []
    if review.get("mode") == "native_retry":
        tools = _tool_lists_by_turn(trace)
        for index, turn in _native_targets(review, trace).items():
            if turn["decision"] != "REPLACE" or index not in assistant_positions:
                continue
            position = assistant_positions[index]
            chosen = _review_message(conversations[position])
            # Pair the original, unassisted proposal with the approved correction.
            original = turn["rejected"][0]
            rejected = _review_message(original.get("proposal"))
            if not chosen or not rejected or _action_key(chosen) == _action_key(rejected):
                continue
            rows.append({
                "prompt": _strip_earlier_reasoning(conversations, position)[:-1],
                "tools": _tools_column(tools[index]),
                "chosen": [chosen],
                "rejected": [rejected],
                "scenario_id": metadata.get("scenario"),
                "source_example_id": f"{path.name}:{line_index}:turn{index}",
                "metadata": {"turn_index": index, "review_reason": original["reason"],
                             "review_mode": "native_retry", "corrections": len(turn["rejected"])},
            })
        return rows
    for turn in turns:
        if not isinstance(turn, dict) or turn.get("decision") != "REPLACE" or turn.get("reviewer_voice"):
            continue
        position = assistant_positions.get(turn.get("turn_index"))
        rejected = _review_message(turn.get("proposal"))
        if position is None or rejected is None:
            continue
        rows.append(_attach_judge_metadata({
            "prompt": conversations[:position],
            "chosen": [conversations[position]],
            "rejected": [rejected],
            "scenario_id": str(metadata.get("scenario") or "unknown"),
            "source_example_id": f"{path.name}:{line_index}:turn{turn.get('turn_index')}",
            "metadata": {
                "source_artifact": path.name,
                "seed_id": ((metadata.get("environment_seed") or {}).get("seed_id")),
                "scenario": metadata.get("scenario"),
                "turn_index": turn.get("turn_index"),
                "structural_replacement": bool(turn.get("structural_replacement")),
                "components_used": turn.get("components_used") or [],
                "review_reason": turn.get("reason"),
            },
        }, row))
    return rows


def _build_sft_row(
    path: Path,
    line_index: int,
    row: Dict[str, Any],
    filter_set: Optional[RolloutFilterSet] = None,
    stats: Optional[FilterStats] = None,
    transcript: str = SFT_TRANSCRIPT_TOOL_ROLE,
    tool_loading_stats: Optional[Dict[str, int]] = None,
    keep_tool_loading_mistakes: bool = False,
    history_stats: Optional[Dict[str, int]] = None,
) -> Optional[Dict[str, Any]]:
    """Project a successful rollout into a full multi-turn SFT row.

    Reconstructs the entire conversation from ``conversation_trace`` in order,
    preserving OpenAI-style assistant ``tool_calls`` and emitting tool-result
    turns as ``tool``-role messages. Only quality positives are projected, and
    the generic filter engine is applied at the ``sft`` target seam.

    A tool-loading episode with any mistaken turn is dropped here (counted as
    ``dropped_episodes``) unless ``keep_tool_loading_mistakes``: depending on
    the trainer's mask a full row may supervise every assistant turn. Use the
    per-turn projection for such episodes. A mid-conversation episode is
    always dropped here (counted in ``history_stats`` as
    ``sft_dropped_episodes``): its scripted
    earlier assistant turns must never be supervised.
    """
    _init_tool_loading_stats(tool_loading_stats)
    full_row = _build_full_sft_row(path, line_index, row, filter_set, stats, transcript)
    if full_row is None:
        return None
    if _has_history(row):
        _count(history_stats, "sft_dropped_episodes")
        return None
    trace = row.get("conversation_trace") or []
    if _captured_reasoning(trace):
        # A full row would show and may supervise every step's reasoning;
        # per_turn rows keep only the target step's.
        _count(tool_loading_stats, "dropped_reasoning_episodes")
        return None
    if not keep_tool_loading_mistakes and _tool_loading_mistake_turns(trace):
        _count(tool_loading_stats, "dropped_episodes")
        return None
    tool_lists = _tool_lists_by_turn(trace)
    if tool_lists:
        distinct = {_tools_column(tools) for tools in tool_lists.values()}
        if len(distinct) > 1:
            # A full row has one tool list; after a load the list changed, so
            # the episode cannot be represented. Use per_turn rows instead.
            _count(tool_loading_stats, "dropped_tool_list_episodes")
            return None
        full_row["tools"] = distinct.pop()
    return full_row


def _proof_world(metadata: Dict[str, Any]) -> Optional[str]:
    environment = metadata.get("resolved_environment_config") or {}
    proof = environment.get("proof") if isinstance(environment, dict) else None
    world = proof.get("world") if isinstance(proof, dict) else None
    return world if isinstance(world, str) else None


def _build_full_sft_row(
    path: Path,
    line_index: int,
    row: Dict[str, Any],
    filter_set: Optional[RolloutFilterSet],
    stats: Optional[FilterStats],
    transcript: str,
) -> Optional[Dict[str, Any]]:
    metadata = row.get("metadata") or {}
    if not _is_quality_positive(metadata):
        return None

    if not _passes_filters(row, "sft", filter_set, stats):
        return None

    trace = row.get("conversation_trace") or []
    if not isinstance(trace, list):
        return None

    conversations, _, has_user, has_assistant = _trace_conversation(trace, transcript)

    if not has_assistant or not has_user:
        return None

    environment = metadata.get("environment") or {}
    episode_trace = environment.get("episode_trace") or {}
    row_metadata = {
        "source_artifact": path.name,
        "seed_id": ((metadata.get("environment_seed") or {}).get("seed_id")),
        "scenario": metadata.get("scenario"),
        "stop_reason": episode_trace.get("stop_reason"),
    }
    if transcript != SFT_TRANSCRIPT_TOOL_ROLE:
        row_metadata["transcript"] = transcript
    world = _proof_world(metadata)
    if world is not None:
        # Matched-twin scenarios: "can" or "cannot", so the share of each can
        # be checked and rebalanced at export.
        row_metadata["world"] = world

    return _attach_judge_metadata({
        "conversations": conversations,
        "label": True,
        "scenario_id": str(metadata.get("scenario") or "unknown"),
        "scenario_family": _scenario_family(metadata),
        "source_example_id": f"{path.name}:{line_index}",
        "total_turns": int(episode_trace.get("total_turns") or 0),
        "metadata": row_metadata,
    }, row)


# Reasoning in native (tool_list) episodes whose teacher's reasoning was
# captured (assistant trace entries carry ``raw.reasoning_content``).
REASONING_REQUIRED_CHOICES = ("after_user", "always", "never")


@dataclass
class ReasoningOptions:
    """How per-turn rows treat captured reasoning.

    ``required``: ``after_user`` (default) rejects a target step with empty
    reasoning when it answers a user message, and keeps empty reasoning on a
    step that follows a tool result; ``always`` rejects every empty target;
    ``never`` rejects none. ``include_earlier``: keep the reasoning of earlier
    steps in the row (off: they render as empty think blocks, as a harness
    that never sends reasoning back shows them). ``max_tokens``: reject a
    target whose reasoning is longer (never truncated). ``leak_patterns``:
    reject a target whose reasoning matches any of these (case-insensitive)
    regular expressions, for example mentions of the generator's
    instructions or scoring.
    """

    required: str = "after_user"
    include_earlier: bool = False
    max_tokens: Optional[int] = None
    leak_patterns: List[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.required not in REASONING_REQUIRED_CHOICES:
            raise ValueError(f"reasoning required must be one of {REASONING_REQUIRED_CHOICES}")
        self._compiled = [re.compile(pattern, re.IGNORECASE) for pattern in self.leak_patterns]

    def rejection(self, reasoning: str, follows: Optional[str], tokens: int) -> Optional[str]:
        empty = not reasoning.strip()
        if empty and (self.required == "always" or (self.required == "after_user" and follows != "tool")):
            return "reasoning_missing"
        if self.max_tokens is not None and tokens > self.max_tokens:
            return "reasoning_too_long"
        if any(pattern.search(reasoning) for pattern in self._compiled):
            return "reasoning_leak"
        return None


def _captured_reasoning(trace: List[Any]) -> Dict[int, Dict[str, Any]]:
    """turn_index -> captured reasoning facts, for assistant steps that recorded reasoning."""
    captured: Dict[int, Dict[str, Any]] = {}
    for turn in trace:
        if not isinstance(turn, dict) or turn.get("kind") != "assistant_response":
            continue
        raw = turn.get("raw") or {}
        if not isinstance(raw, dict) or not isinstance(raw.get("reasoning_content"), str):
            continue
        reasoning = raw["reasoning_content"]
        tokens = raw.get("reasoning_tokens")
        estimated = not isinstance(tokens, int)
        captured[turn.get("turn_index")] = {
            "reasoning": reasoning,
            "follows": turn.get("follows"),
            "follows_detail": turn.get("follows_detail"),
            "final_answer": not raw.get("tool_calls"),
            # The server's count when it reported one; otherwise about 4 characters a token.
            "tokens": (len(reasoning) + 3) // 4 if estimated else tokens,
            "tokens_estimated": estimated,
        }
    return captured


def _strip_earlier_reasoning(
    conversations: List[Dict[str, Any]], position: int, only: Optional[set] = None
) -> List[Dict[str, Any]]:
    """The row up to ``position`` without the reasoning of earlier steps, or of those at ``only`` when given."""
    rows = []
    for index, message in enumerate(conversations[: position + 1]):
        wanted = only is None or index in only
        if index < position and wanted and message.get("role") == "assistant" and "reasoning_content" in message:
            message = {key: value for key, value in message.items() if key != "reasoning_content"}
        rows.append(message)
    return rows


def _record_reasoning_stat(stats: Optional[Dict[str, Any]], facts: Dict[str, Any], outcome: str) -> None:
    if stats is None:
        return
    kind = "final_answer" if facts["final_answer"] else (facts["follows_detail"] or facts["follows"] or "unknown")
    bucket = stats.setdefault(f"step_{kind}", {"targets": 0, "empty": 0, "tokens": []})
    bucket["targets"] += 1
    bucket["empty"] += 0 if facts["reasoning"].strip() else 1
    bucket["tokens"].append(facts["tokens"])
    stats[outcome] = stats.get(outcome, 0) + 1


def reasoning_summary(stats: Dict[str, Any]) -> Dict[str, Any]:
    """Counts and token spread (min/median/max) per step kind.

    Kinds: ``final_answer`` (a text reply with no tool call), else what the
    step answered: ``user``, ``load``, ``result`` or ``error``.
    """
    summary: Dict[str, Any] = {}
    for key, value in stats.items():
        if isinstance(value, dict):
            tokens = value["tokens"]
            summary[key] = {
                "targets": value["targets"],
                "empty": value["empty"],
                "tokens_min_median_max": [min(tokens), statistics.median(tokens), max(tokens)] if tokens else None,
            }
        else:
            summary[key] = value
    return summary


def _build_sft_turn_rows(
    path: Path,
    line_index: int,
    row: Dict[str, Any],
    filter_set: Optional[RolloutFilterSet] = None,
    stats: Optional[FilterStats] = None,
    transcript: str = SFT_TRANSCRIPT_TOOL_ROLE,
    tool_loading_stats: Optional[Dict[str, int]] = None,
    keep_tool_loading_mistakes: bool = False,
    reasoning: Optional[ReasoningOptions] = None,
    reasoning_stats: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """Project a successful rollout into one SFT row per assistant turn.

    Each row is the transcript up to and including one assistant turn, so a
    final-turn loss mask supervises every accepted response in the episode.
    Turns flagged in ``harness_review.reviewer_voice_turns`` are skipped, and
    so are tool-loading mistakes (counted as ``skipped_turns``) unless
    ``keep_tool_loading_mistakes``. Skipped turns stay as context in later rows.

    When the teacher's reasoning was captured (native tool_list episodes),
    each row carries only its target step's ``reasoning_content`` (earlier
    steps lose theirs unless ``reasoning.include_earlier``), targets are
    accepted or rejected by ``reasoning`` (see :class:`ReasoningOptions`),
    and row metadata records ``reasoning_empty``, ``step_follows`` and
    ``reasoning_tokens``. Rejected targets stay as context, and so does a step
    whose thinking the limit ended or that is longer than the limit: without
    its thinking, also where ``reasoning.include_earlier`` keeps the others'.
    With ``resend_reasoning`` the steps after it are no targets either.
    """
    _init_tool_loading_stats(tool_loading_stats)
    reasoning = reasoning or ReasoningOptions()
    full = _build_full_sft_row(path, line_index, row, filter_set, stats, transcript)
    if full is None:
        return []
    trace = row.get("conversation_trace") or []
    conversations, assistant_positions, _, _ = _trace_conversation(trace, transcript)
    review = (((row.get("metadata") or {}).get("environment") or {}).get("harness_review")) or {}
    reviewed = _native_targets(review, trace) if review.get("mode") == "native_retry" else None
    skip_turns = set(review.get("reviewer_voice_turns") or [])
    mistake_turns = set() if keep_tool_loading_mistakes else _tool_loading_mistake_turns(trace)
    limited_turns = left_out_by_limit(trace)
    limited_positions = {assistant_positions[turn] for turn in limited_turns if turn in assistant_positions}
    native = (((row.get("metadata") or {}).get("environment") or {}).get("native_teacher")) or {}
    if limited_turns and native.get("resend_reasoning"):
        # The model read that thought again in every later step, and their rows can't hold it.
        limited_turns = {turn for turn in assistant_positions if turn >= min(limited_turns)}
    tool_lists = _tool_lists_by_turn(trace)
    captured = _captured_reasoning(trace)
    rows: List[Dict[str, Any]] = []
    for turn_index, position in sorted(assistant_positions.items()):
        if turn_index in skip_turns or (reviewed is not None and turn_index not in reviewed):
            continue
        if turn_index in mistake_turns:
            _count(tool_loading_stats, "skipped_turns")
            continue
        if turn_index in limited_turns:
            _count(tool_loading_stats, "thinking_limit_turns")
            continue
        facts = captured.get(turn_index)
        if facts is not None:
            rejected = reasoning.rejection(facts["reasoning"], facts["follows"], facts["tokens"])
            _record_reasoning_stat(reasoning_stats, facts, rejected or "accepted")
            if rejected:
                continue
        turn_row = dict(full)
        if captured and not reasoning.include_earlier:
            turn_row["conversations"] = _strip_earlier_reasoning(conversations, position)
        else:
            turn_row["conversations"] = _strip_earlier_reasoning(conversations, position, only=limited_positions)
        if turn_index in tool_lists:
            # Exactly the list in force at this turn, never the episode's final list.
            turn_row["tools"] = _tools_column(tool_lists[turn_index])
        turn_row["source_example_id"] = f"{full['source_example_id']}:turn{turn_index}"
        turn_row["metadata"] = {**full["metadata"], "turn_index": turn_index}
        if reviewed is not None:
            turn_row["metadata"].update(review_mode="native_retry", corrections=len(reviewed[turn_index]["rejected"]))
        if facts is not None:
            turn_row["metadata"].update(
                reasoning_empty=not facts["reasoning"].strip(),
                step_follows=facts["follows"],
                step_follows_detail=facts["follows_detail"],
                final_answer=facts["final_answer"],
                reasoning_tokens=facts["tokens"],
                reasoning_tokens_estimated=facts["tokens_estimated"],
            )
        rows.append(turn_row)
    return rows


def _build_kto_row(
    path: Path,
    line_index: int,
    row: Dict[str, Any],
    filter_set: Optional[RolloutFilterSet] = None,
    stats: Optional[FilterStats] = None,
    history_stats: Optional[Dict[str, int]] = None,
) -> Optional[Dict[str, Any]]:
    metadata = row.get("metadata") or {}
    label = _kto_label(metadata)
    if label is None or is_unjudged(metadata):
        # Nobody could say whether an unjudged answer was good or bad.
        return None
    if _has_history(row):
        # The first user/assistant messages would be the scripted history's.
        _count(history_stats, "kto_dropped_episodes")
        return None

    conversations = row.get("conversations") or []
    if not isinstance(conversations, list):
        return None

    prompt = _first_message(conversations, "user")
    completion = _first_message(conversations, "assistant")
    if not prompt or not completion:
        return None

    if label is True and not _is_quality_positive(metadata):
        return None
    if label is False and not _is_meaningful_negative(metadata):
        return None

    # Apply config filters at the per-target seam. kto_negative is only filtered
    # when a researcher explicitly lists it in a filter's ``applies_to`` (it is
    # excluded from DEFAULT_FILTER_TARGETS).
    kto_target = "kto_positive" if label is True else "kto_negative"
    if not _passes_filters(row, kto_target, filter_set, stats):
        return None

    return _attach_judge_metadata({
        "conversations": [
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": completion},
        ],
        "label": bool(label),
        "prompt": prompt,
        "completion": completion,
        "scenario_id": str(metadata.get("scenario") or "unknown"),
        "scenario_family": _scenario_family(metadata),
        "source_example_id": f"{path.name}:{line_index}",
        "score_tier": "acceptable" if label else "partial",
        "failure_labels": _issue_labels(metadata),
        "metadata": {
            "source_artifact": path.name,
            "seed_id": ((metadata.get("environment_seed") or {}).get("seed_id")),
            "stop_reason": (((metadata.get("environment") or {}).get("episode_trace") or {}).get("stop_reason")),
            "stage_failures": _stage_failures(metadata),
        },
    }, row)


def _build_grpo_row(
    path: Path,
    line_index: int,
    row: Dict[str, Any],
    filter_set: Optional[RolloutFilterSet] = None,
    stats: Optional[FilterStats] = None,
    history_stats: Optional[Dict[str, int]] = None,
) -> Optional[Dict[str, Any]]:
    metadata = row.get("metadata") or {}
    if not _is_quality_positive(metadata):
        return None

    if _has_history(row):
        # The first user message would be the scripted history's, and the
        # first executed tool is a live one; use --grpo-projection tool_turns.
        _count(history_stats, "grpo_dropped_episodes")
        return None

    if not _passes_filters(row, "grpo", filter_set, stats):
        return None

    conversations = row.get("conversations") or []
    if not isinstance(conversations, list):
        return None

    prompt = _first_message(conversations, "user")
    if not prompt:
        return None

    environment = metadata.get("environment") or {}
    executed_tools = environment.get("executed_tools") or []
    first_tool = executed_tools[0] if executed_tools else {}
    tool_name = first_tool.get("name")
    tool_args = first_tool.get("arguments")
    if not tool_name or tool_args is None:
        return None

    return _attach_judge_metadata({
        "prompt": [{"role": "user", "content": prompt}],
        "scenario_id": str(metadata.get("scenario") or "unknown"),
        "scenario_family": _scenario_family(metadata),
        "source_example_id": f"{path.name}:{line_index}",
        "allowed_tools": sorted({tool.get("name") for tool in executed_tools if tool.get("name")}),
        "environment_passed": True,
        "schema_passed": True,
        "score_value": 1.0,
        "score_tier": "acceptable",
        "stop_reason": ((environment.get("episode_trace") or {}).get("stop_reason")),
        "tool_call_count": int((environment.get("episode_trace") or {}).get("total_tool_calls") or 0),
        "total_turns": int((environment.get("episode_trace") or {}).get("total_turns") or 0),
        "failure_labels": _issue_labels(metadata),
        "ground_truth_tool": tool_name,
        "ground_truth_args_json": json.dumps(tool_args, sort_keys=True) if tool_args is not None else None,
        "metadata": {
            "source_artifact": path.name,
            "seed_id": ((metadata.get("environment_seed") or {}).get("seed_id")),
            "scenario": metadata.get("scenario"),
        },
    }, row)


def _build_grpo_tool_turn_rows(
    path: Path,
    line_index: int,
    row: Dict[str, Any],
    prompt_context: str,
    filter_set: Optional[RolloutFilterSet] = None,
    stats: Optional[FilterStats] = None,
) -> List[Dict[str, Any]]:
    metadata = row.get("metadata") or {}
    if not _is_quality_positive(metadata):
        return []

    if not _passes_filters(row, "grpo", filter_set, stats):
        return []

    trace = row.get("conversation_trace") or []
    if not isinstance(trace, list):
        return []

    rows: List[Dict[str, Any]] = []
    for turn_index, turn in enumerate(trace):
        if turn.get("kind") != "assistant_response":
            continue
        tool_calls = _assistant_tool_calls(turn)
        if not tool_calls:
            continue
        tool_name, tool_args = _tool_call_name_and_args(tool_calls[0])
        if not tool_name or tool_args is None:
            continue
        prompt = _trace_prompt_messages(trace, turn_index, prompt_context)
        if not prompt:
            continue
        rows.append(_attach_judge_metadata({
            "prompt": prompt,
            "scenario_id": str(metadata.get("scenario") or "unknown"),
            "scenario_family": _scenario_family(metadata),
            "source_example_id": f"{path.name}:{line_index}:turn:{turn_index}",
            "allowed_tools": [tool_name],
            "environment_passed": True,
            "schema_passed": True,
            "score_value": 1.0,
            "score_tier": "acceptable",
            "stop_reason": ((metadata.get("environment") or {}).get("episode_trace") or {}).get("stop_reason"),
            "tool_call_count": int(((metadata.get("environment") or {}).get("episode_trace") or {}).get("total_tool_calls") or 0),
            "total_turns": int(((metadata.get("environment") or {}).get("episode_trace") or {}).get("total_turns") or 0),
            "failure_labels": _issue_labels(metadata),
            "ground_truth_tool": tool_name,
            "ground_truth_args_json": json.dumps(tool_args, sort_keys=True) if tool_args is not None else None,
            "metadata": {
                "source_artifact": path.name,
                "seed_id": ((metadata.get("environment_seed") or {}).get("seed_id")),
                "scenario": metadata.get("scenario"),
                "projection": "tool_turns",
                "source_turn_index": turn_index,
                "prompt_context": prompt_context,
            },
        }, row))
    return rows


def _load_filter_set(filter_config: Optional[str]) -> Optional[RolloutFilterSet]:
    """Build a RolloutFilterSet from a YAML config file's projection.filters list.

    The config channel mirrors this file's existing YAML/dict-of-config idiom:
    a single YAML document whose ``projection.filters`` key holds the list of
    declarative filter specs. Returns None when no config is supplied (no-op).
    Invalid specs raise ValueError eagerly (fail-closed) at load time.
    """
    if not filter_config:
        return None
    config = load_yaml(filter_config)
    projection = config.get("projection") if isinstance(config, dict) else None
    filters = (projection or {}).get("filters") if isinstance(projection, dict) else None
    return RolloutFilterSet(filters=filters or [], default_targets=DEFAULT_FILTER_TARGETS)


def _write_jsonl(path: Path, rows: Iterable[Dict[str, Any]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=True) + "\n")
            count += 1
    return count


_HALF_CHARACTER = re.compile("[\ud800-\udfff]")


def holds_half_character(value: Any) -> bool:
    """Whether a row holds half of a character anywhere, a key or JSON kept as text included.

    Tool arguments are often kept as JSON text. There the half character is a backslash and
    letters (``\\ud83d``) until a trainer reads the arguments, so such text is read here too:
    an object, a list, or a single JSON string in quotes.
    """
    waiting = [value]
    while waiting:
        item = waiting.pop()
        if isinstance(item, str):
            if _HALF_CHARACTER.search(item):
                return True
            if item.lstrip()[:1] in ("{", "[", '"'):
                try:
                    waiting.append(json.loads(item))
                except (ValueError, RecursionError):
                    pass
        elif isinstance(item, dict):
            waiting.extend(item)
            waiting.extend(item.values())
        elif isinstance(item, (list, tuple)):
            waiting.extend(item)
    return False


def _without_half_characters(output: str, rows: List[Dict[str, Any]], left_out: Dict[str, List[str]]) -> List[Dict[str, Any]]:
    """Take out the rows that hold half of a character and name them in ``left_out``.

    A text cut in the middle of an emoji ends in half of a character. One such row makes
    the whole file unreadable for ``datasets``, or stops the tokenizer when it is inside
    tool arguments, so the row stays out of the training file.
    """
    kept = []
    for row in rows:
        if holds_half_character(row):
            left_out.setdefault(output, []).append(str(row.get("source_example_id")))
        else:
            kept.append(row)
    return kept


def main() -> int:
    parser = argparse.ArgumentParser(description="Project SynthChat rollout artifacts into canonical/KTO/GRPO datasets.")
    parser.add_argument("--input", action="append", required=True, help="Input rollout JSONL artifact. Repeat for multiple files.")
    parser.add_argument("--canonical-output", required=True, help="Output JSONL path for aggregated canonical records.")
    parser.add_argument("--kto-output", required=True, help="Output JSONL path for projected KTO records.")
    parser.add_argument("--grpo-output", required=True, help="Output JSONL path for projected GRPO records.")
    parser.add_argument(
        "--sft-output",
        default=None,
        help=(
            "Optional output JSONL path for full multi-turn SFT records. When "
            "provided, each quality-positive rollout is projected into a single "
            "multi-turn conversation (system/user/assistant/tool turns). Omit to "
            "skip SFT projection (keeps the existing canonical/KTO/GRPO invocation)."
        ),
    )
    parser.add_argument(
        "--sft-projection",
        choices=["full", "per_turn"],
        default="full",
        help=(
            "How --sft-output projects rollouts: one full multi-turn row per rollout, or one "
            "row per assistant turn ending at that turn (so a final-turn loss mask trains "
            "every accepted turn)."
        ),
    )
    parser.add_argument(
        "--sft-transcript",
        choices=list(SFT_TRANSCRIPTS),
        default=SFT_TRANSCRIPT_TOOL_ROLE,
        help=(
            "How --sft-output renders the transcript. tool_role (default) re-tags tool results "
            "as tool messages and drops the final-text request. rollout copies the messages "
            "exactly as the environment loop showed them (tool results, loaded tool schemas and "
            "the final-text request as user messages), matching what env-GRPO rollouts show."
        ),
    )
    parser.add_argument(
        "--sft-keep-tool-loading-mistakes",
        action="store_true",
        help=(
            "Keep assistant turns that made a tool-loading mistake (wrong group, needless load, call "
            "before load, wrong arguments, unknown name) as SFT targets. By default per_turn rows skip "
            "them as targets (they stay as context) and full rows drop episodes that contain them."
        ),
    )
    parser.add_argument(
        "--sft-reasoning-required",
        choices=REASONING_REQUIRED_CHOICES,
        default="after_user",
        help=(
            "Episodes with captured reasoning (native teacher): which per_turn targets must have "
            "non-empty reasoning. after_user (default, provisional): steps answering a user message; "
            "empty reasoning is kept after a tool result. always / never."
        ),
    )
    parser.add_argument(
        "--sft-include-earlier-reasoning",
        action="store_true",
        help="Keep earlier steps' reasoning in each per_turn row (default: only the target step's).",
    )
    parser.add_argument(
        "--sft-reasoning-max-tokens",
        type=int,
        default=None,
        help="Reject per_turn targets whose reasoning is longer than this many tokens (never truncated).",
    )
    parser.add_argument(
        "--sft-reasoning-leak-pattern",
        action="append",
        default=[],
        help="Reject per_turn targets whose reasoning matches this case-insensitive regex. Repeatable.",
    )
    parser.add_argument(
        "--include-failed-tries",
        action="store_true",
        help=(
            "Let tries the final judge failed into the KTO export, under the same rules as any other "
            "rollout. By default a failed try is in no training export."
        ),
    )
    parser.add_argument(
        "--dpo-output",
        default=None,
        help=(
            "Optional output JSONL path for DPO preference pairs from harness-review "
            "replacements (chosen = executed correction, rejected = student proposal). "
            "Only rollouts carrying metadata.environment.harness_review produce rows."
        ),
    )
    parser.add_argument(
        "--grpo-projection",
        choices=["first_tool", "tool_turns"],
        default="first_tool",
        help="How to project successful rollouts into GRPO rows.",
    )
    parser.add_argument(
        "--grpo-prompt-context",
        choices=["user_only", "prior_real_messages"],
        default="user_only",
        help="Prompt context for tool_turns projection. prior_real_messages keeps user/assistant/tool-feedback turns and drops system/judge/validation turns.",
    )
    parser.add_argument(
        "--filter-config",
        default=None,
        help=(
            "Path to a YAML file with a 'projection.filters' list of declarative "
            "rollout filters applied per projection target "
            f"({', '.join(PROJECTION_TARGETS)}). See shared/validation/rollout_filters.py "
            "for the spec and a YAML example."
        ),
    )
    args = parser.parse_args()

    filter_set = _load_filter_set(args.filter_config)
    filter_stats = FilterStats()

    input_paths = [Path(item).expanduser().resolve() for item in args.input]
    canonical_rows: List[Dict[str, Any]] = []
    kto_rows: List[Dict[str, Any]] = []
    grpo_rows: List[Dict[str, Any]] = []
    sft_rows: List[Dict[str, Any]] = []
    dpo_rows: List[Dict[str, Any]] = []
    tool_loading_stats: Dict[str, int] = {"skipped_turns": 0, "dropped_episodes": 0, "dropped_tool_list_episodes": 0}
    history_stats: Dict[str, int] = {"sft_dropped_episodes": 0, "kto_dropped_episodes": 0, "grpo_dropped_episodes": 0}

    reasoning_options = ReasoningOptions(
        required=args.sft_reasoning_required,
        include_earlier=args.sft_include_earlier_reasoning,
        max_tokens=args.sft_reasoning_max_tokens,
        leak_patterns=list(args.sft_reasoning_leak_pattern),
    )
    reasoning_stats: Dict[str, Any] = {}
    failed_tries_left_out = 0
    left_out: List[Dict[str, Any]] = []
    failed_examples = 0
    canonical_ids: List[str] = []

    for path, line_index, row in _iter_records(input_paths):
        canonical_rows.append(_build_canonical_row(path, row))
        canonical_ids.append(f"{path.name}:{line_index}")
        failed_examples += not _is_quality_positive(row["metadata"])
        for earlier in failed_tries(row):
            if not args.include_failed_tries:
                failed_tries_left_out += 1
                continue
            if left_out_by_limit(earlier.get("conversation_trace")):
                continue
            kto_row = _build_kto_row(path, line_index, earlier, filter_set, filter_stats, history_stats)
            if kto_row is not None:
                kto_row["source_example_id"] += f":try{earlier['metadata']['tries']['number']}"
                kto_row["metadata"]["try"] = try_link(earlier["metadata"])
                kto_rows.append(kto_row)
        tries = try_info(row["metadata"])
        reasons = left_out_reasons(row["metadata"])
        if reasons:
            if tries.get("verdict") != "failed":
                left_out.append({"source_example_id": f"{path.name}:{line_index}", "reasons": reasons})
                continue
            if not args.include_failed_tries:
                failed_tries_left_out += 1
                continue
        starts = [(rows, len(rows)) for rows in (kto_rows, sft_rows, dpo_rows, grpo_rows)]
        # Such an episode only gives per-turn SFT rows, for its other steps. The
        # other rows stand for the whole answer.
        limited = bool(left_out_by_limit(row.get("conversation_trace")))
        if limited:
            _count(tool_loading_stats, "thinking_limit_episodes")
        kto_row = None if limited else _build_kto_row(path, line_index, row, filter_set, filter_stats, history_stats)
        if kto_row is not None:
            kto_rows.append(kto_row)
        if args.sft_output and args.sft_projection == "per_turn":
            sft_rows.extend(
                _build_sft_turn_rows(
                    path, line_index, row, filter_set, filter_stats, args.sft_transcript,
                    tool_loading_stats=tool_loading_stats,
                    keep_tool_loading_mistakes=args.sft_keep_tool_loading_mistakes,
                    reasoning=reasoning_options,
                    reasoning_stats=reasoning_stats,
                )
            )
        elif args.sft_output and not limited:
            sft_row = _build_sft_row(
                path, line_index, row, filter_set, filter_stats, args.sft_transcript,
                tool_loading_stats=tool_loading_stats,
                keep_tool_loading_mistakes=args.sft_keep_tool_loading_mistakes,
                history_stats=history_stats,
            )
            if sft_row is not None:
                sft_rows.append(sft_row)
        if args.dpo_output and not limited:
            dpo_rows.extend(_build_dpo_rows(path, line_index, row, filter_set, filter_stats))
        if limited:
            pass
        elif args.grpo_projection == "tool_turns":
            grpo_rows.extend(
                _build_grpo_tool_turn_rows(
                    path, line_index, row, args.grpo_prompt_context, filter_set, filter_stats
                )
            )
        else:
            grpo_row = _build_grpo_row(path, line_index, row, filter_set, filter_stats, history_stats)
            if grpo_row is not None:
                grpo_rows.append(grpo_row)
        if tries is not None:
            for rows, start in starts:
                for new_row in rows[start:]:
                    new_row["metadata"]["try"] = try_link(row["metadata"])

    half_characters: Dict[str, List[str]] = {}
    canonical_count = _write_jsonl(Path(args.canonical_output), canonical_rows)
    kto_count = _write_jsonl(Path(args.kto_output), _without_half_characters("kto", kto_rows, half_characters))
    grpo_count = _write_jsonl(Path(args.grpo_output), _without_half_characters("grpo", grpo_rows, half_characters))

    summary: Dict[str, Any] = {
        "canonical_output": str(Path(args.canonical_output)),
        "canonical_count": canonical_count,
        "kto_output": str(Path(args.kto_output)),
        "kto_count": kto_count,
        "grpo_output": str(Path(args.grpo_output)),
        "grpo_count": grpo_count,
        "grpo_projection": args.grpo_projection,
        "grpo_prompt_context": args.grpo_prompt_context,
        # Mid-conversation episodes these projections cannot represent.
        "kto_history_episodes_dropped": history_stats["kto_dropped_episodes"],
        "grpo_history_episodes_dropped": history_stats["grpo_dropped_episodes"],
    }
    if failed_examples:
        # In no SFT, GRPO or DPO output, and no KTO positive.
        summary["failed_examples"] = failed_examples
    if failed_tries_left_out:
        summary["failed_tries_left_out"] = failed_tries_left_out
    if tool_loading_stats.get("thinking_limit_episodes"):
        summary["thinking_limit_episodes"] = tool_loading_stats["thinking_limit_episodes"]
    if left_out:
        # Right answers that mention their feedback, and answers without a verdict.
        summary["left_out_of_training"] = left_out
    if args.sft_output:
        sft_kept = _without_half_characters("sft", sft_rows, half_characters)
        # Counted as accepted when their row was built.
        refused = sum("reasoning_empty" in row["metadata"] for row in sft_rows) - sum("reasoning_empty" in row["metadata"] for row in sft_kept)
        if refused:
            reasoning_stats["accepted"] -= refused
            reasoning_stats["half_a_character"] = refused
        sft_count = _write_jsonl(Path(args.sft_output), sft_kept)
        summary["sft_output"] = str(Path(args.sft_output))
        summary["sft_count"] = sft_count
        summary["sft_projection"] = args.sft_projection
        summary["sft_transcript"] = args.sft_transcript
        summary["sft_tool_loading_mistake_turns_skipped"] = tool_loading_stats["skipped_turns"]
        summary["sft_tool_loading_episodes_dropped"] = tool_loading_stats["dropped_episodes"]
        if tool_loading_stats["dropped_tool_list_episodes"]:
            summary["sft_tool_list_episodes_dropped"] = tool_loading_stats["dropped_tool_list_episodes"]
        if tool_loading_stats.get("thinking_limit_turns"):
            summary["sft_thinking_limit_turns_skipped"] = tool_loading_stats["thinking_limit_turns"]
        summary["sft_history_episodes_dropped"] = history_stats["sft_dropped_episodes"]
        if tool_loading_stats.get("dropped_reasoning_episodes"):
            summary["sft_reasoning_episodes_dropped"] = tool_loading_stats["dropped_reasoning_episodes"]
        if reasoning_stats:
            summary["sft_reasoning"] = reasoning_summary(reasoning_stats)
    if args.dpo_output:
        summary["dpo_output"] = str(Path(args.dpo_output))
        summary["dpo_count"] = _write_jsonl(Path(args.dpo_output), _without_half_characters("dpo", dpo_rows, half_characters))
    if filter_set is not None and not filter_set.is_empty:
        summary["filter_config"] = str(Path(args.filter_config))
        summary["filter_stats"] = filter_stats.as_dict()
    if half_characters:
        # Rows that would make their training file unreadable. The canonical file keeps them.
        summary["left_out_with_half_a_character"] = half_characters
    canonical_halves = [name for name, row in zip(canonical_ids, canonical_rows) if holds_half_character(row)]
    if canonical_halves:
        # Kept as they were made. Written as text, a half character can't be told from text that says "\\ud83d".
        plain = any(_HALF_CHARACTER.search(json.dumps(row, ensure_ascii=False)) for row in canonical_rows)
        summary["canonical_half_characters"] = {"examples": canonical_halves, "stops_datasets_from_loading_the_file": plain}
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
