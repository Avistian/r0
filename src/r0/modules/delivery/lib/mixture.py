"""Immutable prepared synthetic tasks with no online generation request."""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

from r0.modules.delivery.lib.compact_codec import read_compact_episode
from r0.modules.delivery.lib.contracts import digest
from r0.modules.episodes import CompactEpisode


@dataclass(frozen=True)
class PreparedEntry:
    identity: str
    stratum: str
    size: int
    sha256: str
    folder: Path

    def verify(self) -> Path:
        path = self.folder / f"{self.identity}.npz"
        if (
            path.is_symlink()
            or not path.is_file()
            or path.stat().st_size != self.size
            or hashlib.sha256(path.read_bytes()).hexdigest() != self.sha256
        ):
            raise ValueError("prepared mixture payload mismatch")
        return path

    def read(self) -> CompactEpisode:
        episode = read_compact_episode(self.verify())
        if episode.episode_id != self.identity or episode.source_task_id != self.identity:
            raise ValueError("prepared mixture episode mismatch")
        return episode


@dataclass(frozen=True)
class PreparedSchedule:
    identity: str
    tasks: tuple[PreparedEntry, ...]


def _hash(value: str) -> bool:
    return type(value) is str and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def schedule(
    folder: Path, schedule_sha256: str, recipe_sha256: str, storage_bytes: int
) -> PreparedSchedule:
    path = folder / "schedule.json"
    if (
        type(storage_bytes) is not int
        or storage_bytes <= 0
        or path.is_symlink()
        or not path.is_file()
        or path.stat().st_size > storage_bytes
    ):
        raise ValueError("missing or oversized prepared schedule")
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != schedule_sha256:
        raise ValueError("prepared schedule digest mismatch")
    data: dict[str, Any] = json.loads(raw)
    if (
        type(data) is not dict
        or not {"recipe", "identity", "tasks"} <= data.keys()
        or type(data["tasks"]) is not list
    ):
        raise ValueError("invalid prepared schedule")
    if not _hash(recipe_sha256) or data["recipe"] != recipe_sha256:
        raise ValueError("prepared recipe mismatch")
    entries = cast(list[dict[str, Any]], data["tasks"])
    identity = digest(dict(recipe=recipe_sha256, tasks=entries))
    if identity != data["identity"]:
        raise ValueError("prepared schedule identity mismatch")
    try:
        tasks = tuple(PreparedEntry(folder=folder, **r) for r in entries)
    except TypeError as exc:
        raise ValueError("invalid prepared schedule entry") from exc
    for t in tasks:
        if not (
            _hash(t.identity)
            and _hash(t.sha256)
            and type(t.size) is int
            and t.size > 0
            and type(t.stratum) is str
            and t.stratum
        ):
            raise ValueError("invalid prepared task")
    if not tasks or len({t.identity for t in tasks}) != len(tasks):
        raise ValueError("empty or duplicate prepared inventory")
    if len(raw) + sum(t.size for t in tasks) > storage_bytes:
        raise ValueError("prepared inventory exceeds storage allowance")
    if {p.name for p in folder.iterdir()} != {
        "schedule.json",
        *(f"{t.identity}.npz" for t in tasks),
    }:
        raise ValueError("prepared inventory file mismatch")
    for t in tasks:
        t.verify()
    return PreparedSchedule(identity, tasks)
