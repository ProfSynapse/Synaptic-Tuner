"""SynthChat Tries File - finished tries on disk before the next one starts.

Location: SynthChat/tries_file.py
Purpose: A run that allows more than one try (``final_judge.judge.tries``)
         writes each try to ``<output>.tries.ndjson`` the moment it ends, so a
         crash, a timeout or a killed process loses nothing that was finished.
Usage: modes/generate.py opens it next to the output; tries.py writes it;
       ``generate --resume-tries`` finishes the episodes it holds.

One JSON object per line. A ``job`` record holds everything before the answer
(so a resumed try starts from exactly the same point) and each ``try`` record a
whole try, its verdict and the guidance for the next one. ``episode_finished``
is true on an episode's last try. An episode without such a record, or whose
row never reached the output, was interrupted. Such an episode has no row in
the output, so nothing can take it for a pass or export it. The file is not a
dataset: its records have no top-level metadata and its name does not end in
``.jsonl``. It is removed once every episode in it has its row.
"""

import json
import os
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

TRIES_SUFFIX = ".tries.ndjson"
# Worker threads each have their own generator but share one file.
_LOCK = threading.Lock()


@dataclass
class SavedEpisode:
    """One episode as the file has it."""

    episode_id: str
    job: Dict[str, Any]
    attempts: List[Dict[str, Any]] = field(default_factory=list)
    next_guidance: Optional[str] = None
    next_points: List[Dict[str, str]] = field(default_factory=list)
    finished: bool = False


class TriesFile:
    def __init__(self, output_file: Path):
        self.output_file = Path(output_file)
        self.path = self.output_file.with_name(self.output_file.name + TRIES_SUFFIX)

    def write_job(self, episode_id: str, job: Dict[str, Any]) -> None:
        self._append({"record": "job", "episode_id": episode_id, "job": job})

    def write_try(
        self,
        episode_id: str,
        attempt: Dict[str, Any],
        *,
        finished: bool,
        next_guidance: Optional[str] = None,
        next_points: Optional[List[Dict[str, str]]] = None,
    ) -> None:
        self._append(
            {
                "record": "try",
                "episode_id": episode_id,
                "episode_finished": finished,
                "attempt": attempt,
                "next_guidance": next_guidance,
                "next_points": list(next_points or []),
            }
        )

    def _append(self, record: Dict[str, Any]) -> None:
        line = (json.dumps(record, ensure_ascii=False) + "\n").encode("utf-8")
        with _LOCK:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            drop_torn_line(self.path)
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
            drop_torn_line(self.path)
            lines = self.path.read_bytes().decode("utf-8").split("\n")[:-1]
        for line in lines:
            record = json.loads(line)
            if record["record"] == "job":
                found[record["episode_id"]] = SavedEpisode(record["episode_id"], record["job"])
                continue
            episode = found[record["episode_id"]]
            episode.attempts.append(record["attempt"])
            episode.next_guidance = record["next_guidance"]
            episode.next_points = record["next_points"]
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
                if not line.endswith(b"\n"):
                    break  # a row the process was killed while writing
                metadata = json.loads(line).get("metadata") or {}
                ids.add((metadata.get("tries") or {}).get("episode_id"))
        return ids


def drop_torn_line(path: Path) -> None:
    """Cut off a last line that was only partly written when the process died."""
    path = Path(path)
    if not path.exists():
        return
    with path.open("rb+") as handle:
        size = handle.seek(0, os.SEEK_END)
        end = size
        while end:
            start = max(0, end - 65536)
            handle.seek(start)
            newline = handle.read(end - start).rfind(b"\n")
            if newline >= 0:
                end = start + newline + 1
                break
            end = start
        if end != size:
            handle.truncate(end)
