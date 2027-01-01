#!/usr/bin/env python3
"""Find training rows that were exported from examples that failed.

``generate`` writes every example, also one that failed. An earlier
``project_rollout_datasets.py`` took a failed example for a good one when its
environment had passed and no review had failed: for example a reply cut off
at the token limit on the last step, whose half thought then became a training
target. This script checks files that were exported back then.

    python SynthChat/scripts/find_failed_example_rows.py \\
        --rollouts run.jsonl --export sft.jsonl --export grpo.jsonl

``--rollouts`` takes the files that ``generate`` wrote, or the export's
canonical output. Without them nothing says which example failed; then
``--export`` alone lists the rows whose last thought stops in the middle of a
sentence, which is only a hint.

It also lists the rows that hold half of a character, as a text cut in the
middle of an emoji leaves it, also inside JSON kept as text such as tool
arguments. An earlier export wrote such rows, and one of them makes the whole
file unreadable for ``datasets`` or stops the tokenizer.

Rows are named after their input file, so two ``--rollouts`` files with the
same name are refused. A canonical output made from two such files can't be
checked reliably. Repeated full source row IDs in one export are reported as
``duplicate_source_example_ids``; the source-dependent findings are then
inconclusive. Distinct turn and try suffixes are separate rows.

Prints one JSON report and returns 1 when a row was found, or 2 if duplicate
source IDs make the audit inconclusive. A clean report does not establish that
a canonical output had unique input basenames.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from SynthChat.scripts.project_rollout_datasets import _iter_records, _stage_failures, holds_half_character  # noqa: E402

# "run.jsonl:4", "run.jsonl:4:turn2" (SFT), "run.jsonl:4:turn:2" (GRPO) and "run.jsonl:4:try1" (KTO).
_EXAMPLE_ID = re.compile(r"^(.*?:\d+)(?::(?:turn:?\d+|try\d+))*$")
# What a finished thought ends with, quotes and brackets after it included.
_ENDS_A_SENTENCE = re.compile(r"[.!?:…。！？`*][\"'”’)\]}*`\s]*$")
_THINK = re.compile(r"<think>(.*?)(?:</think>|$)", re.S)


def failed_examples(paths: List[Path]) -> Dict[str, Dict[str, Any]]:
    """The examples that failed and were once exported as good ones, by the id their rows have."""
    found: Dict[str, Dict[str, Any]] = {}
    seen: Dict[str, int] = {}
    for path, line_index, row in _iter_records(paths):
        metadata = row["metadata"]
        artifact = metadata.get("aggregate_source_artifact")
        if artifact:
            # A canonical output: the rows of each input file, in their order.
            line_index = seen[artifact] = seen.get(artifact, -1) + 1
        failed = ((metadata.get("labels") or {}).get("filter") or {}).get("stage_failures") or []
        passed = bool((metadata.get("environment") or {}).get("passed"))
        if failed and passed and not _stage_failures(metadata):
            native = (metadata.get("environment") or {}).get("native_teacher") or {}
            found[f"{artifact or path.name}:{line_index}"] = {
                "failed_stages": sorted(str(stage) for stage in failed),
                "replies_cut_off": int(native.get("truncated_replies") or 0),
            }
    return found


def last_thought(row: Dict[str, Any]) -> Optional[str]:
    """The thinking of a row's last assistant message, kept apart or inside ``<think>``."""
    messages = row.get("conversations") or []
    last = messages[-1] if messages and isinstance(messages[-1], dict) else {}
    if last.get("role") not in ("assistant", "gpt"):
        return None
    apart = last.get("reasoning_content")
    if isinstance(apart, str) and apart.strip():
        return apart
    inside = _THINK.search(last.get("content") or last.get("value") or "")
    return inside.group(1) if inside and inside.group(1).strip() else None


def check_export(path: Path, failed: Dict[str, Dict[str, Any]], with_rollouts: bool) -> Dict[str, Any]:
    rows = 0
    from_failed: List[str] = []
    mid_sentence: List[str] = []
    half_character: List[str] = []
    seen_ids: Set[str] = set()
    duplicate_ids: Set[str] = set()
    with path.open("r", encoding="utf-8") as handle:
        for number, line in enumerate(handle):
            if not line.strip():
                continue
            row = json.loads(line)
            rows += 1
            row_id = str(row.get("source_example_id") or f"line {number}")
            example = _EXAMPLE_ID.match(row_id)
            if example:
                if row_id in seen_ids:
                    duplicate_ids.add(row_id)
                seen_ids.add(row_id)
            if example and example.group(1) in failed:
                from_failed.append(row_id)
            thought = last_thought(row)
            if thought is not None and not _ENDS_A_SENTENCE.search(thought.strip()):
                mid_sentence.append(row_id)
            if holds_half_character(row):
                half_character.append(row_id)
    report: Dict[str, Any] = {"rows": rows}
    if with_rollouts:
        report["rows_from_failed_examples"] = from_failed
    if duplicate_ids:
        report["duplicate_source_example_ids"] = sorted(duplicate_ids)
    report["last_thought_stops_mid_sentence"] = mid_sentence
    report["rows_with_half_a_character"] = half_character
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rollouts", action="append", default=[], help="A file that generate wrote, or a canonical output. Repeatable.")
    parser.add_argument("--export", action="append", default=[], help="An exported SFT, GRPO, DPO or KTO file to check. Repeatable.")
    args = parser.parse_args()
    if not args.rollouts and not args.export:
        parser.error("give --rollouts, --export or both")
    names = [Path(item).name for item in args.rollouts]
    twice = sorted({name for name in names if names.count(name) > 1})
    if twice:
        # Rows are named after their file, so two files with one name can't be told apart.
        parser.error(f"two --rollouts files are called {twice[0]}: check them one at a time")
    failed = failed_examples([Path(item) for item in args.rollouts])
    exports = {item: check_export(Path(item), failed, bool(args.rollouts)) for item in args.export}
    report: Dict[str, Any] = {}
    if args.rollouts:
        report["failed_examples_once_exported_as_good"] = failed
    if exports:
        report["exports"] = exports
    print(json.dumps(report, indent=2))
    if any(found.get("duplicate_source_example_ids") for found in exports.values()):
        return 2
    hit = any(found.get("rows_from_failed_examples") or found["rows_with_half_a_character"] for found in exports.values())
    return 1 if hit or (failed and not exports) else 0


if __name__ == "__main__":
    raise SystemExit(main())
