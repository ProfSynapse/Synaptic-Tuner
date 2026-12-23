"""SynthChat Tries File - finished tries on disk before the next one starts.

Location: SynthChat/tries_file.py
Purpose: A run that allows more than one try (``final_judge.judge.tries``)
         writes each try to ``<output>.tries.ndjson`` the moment it ends, so a
         crash, a timeout or a killed process loses nothing that was finished.
Usage: modes/generate.py opens it next to the output; tries.py writes it;
       ``generate --resume-tries`` finishes the episodes it holds.

One JSON object per line. A ``job`` record holds everything before the answer
(so a resumed try starts from exactly the same point) and each ``try`` record a
whole try, its verdict and the private feedback for the next one.
``episode_finished`` is true on an episode's last try, and a ``stopped`` record
says why no further try could be made. An episode without such
a record, or whose row never reached the output, was interrupted: it has no row
in the output, so nothing can take it for a pass or export it. The file is not
a dataset: its records have no top-level metadata and its name does not end in
``.jsonl``. It is removed once every episode in it has its row.
"""

import json
import os
import re
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

from .result_writer import set_aside_torn_line

TRIES_SUFFIX = ".tries.ndjson"
# Worker threads each have their own generator but share one file.
_LOCK = threading.Lock()
# Half of a character that takes two units in UTF-16: what a model or a tool leaves when it cuts a text in the
# middle of an emoji. UTF-8 has no bytes for it.
_HALF_CHARACTER = re.compile("[\ud800-\udfff]")


@dataclass
class SavedEpisode:
    """One episode as the file has it."""

    episode_id: str
    job: Dict[str, Any]
    attempts: List[Dict[str, Any]] = field(default_factory=list)
    next_feedback: Optional[str] = None
    finished: bool = False
    # Why the next try could not be made, when the server refused it.
    stopped: Optional[Dict[str, Any]] = None


class TriesFile:
    def __init__(self, output_file: Path):
        self.output_file = Path(output_file)
        self.path = self.output_file.with_name(self.output_file.name + TRIES_SUFFIX)

    def write_job(self, episode_id: str, job: Dict[str, Any]) -> None:
        self._append({"record": "job", "episode_id": episode_id, "job": job})

    def write_try(
        self, episode_id: str, attempt: Dict[str, Any], *, finished: bool, next_feedback: Optional[str] = None
    ) -> None:
        self._append(
            {
                "record": "try",
                "episode_id": episode_id,
                "episode_finished": finished,
                "attempt": attempt,
                "next_feedback": next_feedback,
            }
        )

    def write_stopped(self, episode_id: str, stopped: Dict[str, Any]) -> None:
        self._append({"record": "stopped", "episode_id": episode_id, "stopped": stopped})

    def _append(self, record: Dict[str, Any]) -> None:
        # A half character is written as its escape, like in the output's rows, and read back as it was.
        text = _HALF_CHARACTER.sub(lambda half: f"\\u{ord(half.group()):04x}", json.dumps(record, ensure_ascii=False))
        line = (text + "\n").encode("utf-8")
        with _LOCK:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            set_aside_torn_line(self.path)
            with self.path.open("ab") as handle:
                handle.write(line)
                handle.flush()
                os.fsync(handle.fileno())

    def episodes(self) -> List[SavedEpisode]:
        """Every episode in the file, in the order they started."""
        if not self.path.exists():
            return []
        found: Dict[str, SavedEpisode] = {}
        with _LOCK:
            set_aside_torn_line(self.path)
            lines = self.path.read_bytes().decode("utf-8").split("\n")[:-1]
        for line in lines:
            record = json.loads(line)
            if record["record"] == "job":
                found[record["episode_id"]] = SavedEpisode(record["episode_id"], record["job"])
                continue
            episode = found[record["episode_id"]]
            if record["record"] == "stopped":
                episode.stopped, episode.finished = record["stopped"], True
                continue
            episode.attempts.append(record["attempt"])
            episode.next_feedback = record["next_feedback"]
            episode.finished = record["episode_finished"]
        return list(found.values())

    def interrupted(self) -> List[SavedEpisode]:
        """Episodes without a row in the output."""
        episodes = self.episodes()
        if not episodes:
            return []
        written = self._written_ids()
        return [episode for episode in episodes if episode.episode_id not in written]

    def remove_if_complete(self) -> bool:
        """Remove the file once the output holds every episode, tries included."""
        if not self.path.exists() or self.interrupted():
            return False
        with self.output_file.open("ab") as handle:
            os.fsync(handle.fileno())  # the rows are on disk before their only other copy goes
        self.path.unlink()
        return True

    def _written_ids(self) -> Set[str]:
        ids: Set[str] = set()
        if not self.output_file.exists():
            return ids
        with self.output_file.open("rb") as handle:
            for line in handle:
                try:
                    row = json.loads(line)
                except ValueError:
                    continue  # a row the process was killed while writing
                metadata = (row.get("metadata") if isinstance(row, dict) else None) or {}
                ids.add((metadata.get("tries") or {}).get("episode_id"))
        return ids
