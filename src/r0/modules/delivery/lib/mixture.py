"""Immutable prepared synthetic tasks with no online generation request."""

import hashlib
import json
import time
from collections.abc import Callable
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass
from io import BytesIO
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

    def verified_bytes(self) -> bytes:
        path = self.folder / f"{self.identity}.npz"
        if path.is_symlink() or not path.is_file() or path.stat().st_size != self.size:
            raise ValueError("prepared mixture payload mismatch")
        raw = path.read_bytes()
        if len(raw) != self.size or hashlib.sha256(raw).hexdigest() != self.sha256:
            raise ValueError("prepared mixture payload mismatch")
        return raw

    def read(self) -> CompactEpisode:
        episode = read_compact_episode(BytesIO(self.verified_bytes()))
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
    folder: Path,
    schedule_sha256: str,
    recipe_sha256: str,
    storage_bytes: int,
    *,
    task_limit: int | None,
    workers: int,
    preverify: bool,
    progress: Callable[[str], None] | None,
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
    if preverify and {p.name for p in folder.iterdir()} != {
        "schedule.json",
        *(f"{t.identity}.npz" for t in tasks),
    }:
        raise ValueError("prepared inventory file mismatch")
    # Keep the original schedule identity and bound speculative reads.
    # PreparedEntry.read hashes the bytes it decodes in either mode.
    if task_limit is not None:
        if type(task_limit) is not int or not 1 <= task_limit <= len(tasks):
            raise ValueError("invalid prepared task limit")
        tasks = tasks[:task_limit]
    if preverify:
        _verify(tasks, workers, progress)
    return PreparedSchedule(identity, tasks)


def _verify(
    tasks: tuple[PreparedEntry, ...], workers: int, progress: Callable[[str], None] | None
) -> None:
    """Bound reads in flight and report liveness even when a read stalls."""
    total = len(tasks)
    verified = 0
    start = time.monotonic()

    def report() -> None:
        if progress is None:
            return
        elapsed = time.monotonic() - start
        rate = verified / elapsed if elapsed else 0
        eta = f"{(total - verified) / rate:.1f}" if rate else "unknown"
        progress(
            f"stage=verification verified={verified}/{total} elapsed_seconds={elapsed:.1f} "
            f"files_per_second={rate:.2f} eta_seconds={eta}"
        )

    def verify(task: PreparedEntry) -> None:
        task.verified_bytes()

    report()
    deadline = start + 10
    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending = {pool.submit(verify, task) for task in tasks[:workers]}
        remaining = iter(tasks[workers:])
        while pending:
            done, pending = wait(
                pending, timeout=max(0, deadline - time.monotonic()), return_when=FIRST_COMPLETED
            )
            for future in done:
                future.result()
                verified += 1
                task = next(remaining, None)
                if task is not None:
                    pending.add(pool.submit(verify, task))
            if time.monotonic() >= deadline or verified == total:
                report()
                deadline = time.monotonic() + 10
