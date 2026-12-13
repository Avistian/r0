"""Publish a capped candidate-6 spool and exercise the trainer's prepared-only source."""

import argparse
import csv
import hashlib
import json
import shutil
from dataclasses import asdict, dataclass
from functools import cached_property
from pathlib import Path

from confirm import digest
from numeric_storage import delivery
from numeric_validation import FREEZE, PAIRS
from portfolio import ledger
from robust_report import save

from r0.modules.delivery import DeliverySource, read_compact_episode

CAP = 600 * 2**20
BATCH = 8


@dataclass(frozen=True)
class Entry:
    identity: str
    stratum: str
    sha256: str
    size: int


@dataclass(frozen=True)
class Schedule:
    tasks: tuple[Entry, ...]
    recipe: str | None = None

    def __post_init__(self):
        if self.recipe is not None and (
            len(self.recipe) != 64 or any(c not in "0123456789abcdef" for c in self.recipe)
        ):
            raise ValueError("invalid recipe digest")
        if not self.tasks or len({e.identity for e in self.tasks}) != len(self.tasks):
            raise ValueError("empty or duplicate schedule")
        if any(
            not e.identity or Path(e.identity).name != e.identity or e.size <= 0 for e in self.tasks
        ):
            raise ValueError("invalid inventory entry")

    @cached_property
    def identity(self):
        data = dict(
            recipe=self.recipe or digest(FREEZE.parent / "replay.json"),
            tasks=[asdict(t) for t in self.tasks],
        )
        return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


def checked(folder, item):
    path = folder / f"{item.identity}.npz"
    if not path.is_file() or path.stat().st_size != item.size or digest(path) != item.sha256:
        raise ValueError("compact payload mismatch")
    episode = read_compact_episode(path)
    if (
        episode.episode_id,
        episode.source_task_id,
        episode.context_count,
        len(episode.query_ids),
    ) != (item.identity, item.identity, 614, 410):
        raise ValueError("compact identity or shape mismatch")
    return episode


def reader(schedule, folder, events, workers, prefetch):
    # This recorded schedule supplies only identity and stratum. These transformed
    # responses have no RunRequest and must never fall back to online generation.
    return DeliverySource(
        schedule,
        events,
        workers=workers,
        prefetch=prefetch,
        mode="saved",
        prepared_only=True,
        batch_datasets=BATCH,
        episode_reader=lambda e: checked(folder, e),
    )


def schedule(root, out):
    items = []
    for seed, _ in PAIRS:
        folder = out / str(seed)
        path = delivery(root, seed)
        receipt = json.loads((folder / "storage.json").read_bytes())
        audit = json.loads((folder / "inventory.json").read_bytes())
        trace = folder / "trace.jsonl"
        if (
            digest(trace) != receipt["trace"]
            or digest(path) != receipt["delivery"]
            or digest(folder / "storage.json") != audit["storage"]
        ):
            raise ValueError("changed preparation receipt")
        rows = {r["identity"]: r for r in ledger(trace)}
        with path.open() as stream:
            ids = [r["identity"] for r in csv.DictReader(stream) if int(r["delivered"])]
        if len(ids) != 1008 or len(rows) != 2400:
            raise ValueError("wrong inventory size")
        for key in ids:
            r = rows[key]
            if not r["accepted"]:
                raise ValueError("rejected episode in schedule")
            items.append(
                (
                    Entry(key, r["family"], r["sha256"], r["payload"]),
                    folder / "spool" / f"{r['address']}.npz",
                )
            )
    return Schedule(tuple(item for item, _ in items)), items


def publish(root, out):
    plan, items = schedule(root, out)
    target = out / "ready"
    stage = out / "staging"
    if target.exists():
        raise ValueError("published inventory exists")
    stage.mkdir()
    total = sum(item.size for item in plan.tasks)
    if total > CAP:
        raise ValueError("payload exceeds cap")
    for item, source in items:
        if source.stat().st_size != item.size or digest(source) != item.sha256:
            raise ValueError("changed staging input")
        shutil.copyfile(source, stage / f"{item.identity}.npz")
        checked(stage, item)
    save(
        stage / "schedule.json", dict(identity=plan.identity, tasks=[asdict(t) for t in plan.tasks])
    )
    occupied = sum(p.stat().st_size for p in stage.iterdir())
    if occupied > CAP:
        raise ValueError("inventory with receipt exceeds cap")
    stage.rename(target)
    save(
        out / "published.json",
        dict(
            identity=plan.identity,
            cap=CAP,
            occupied=occupied,
            payload=total,
            tasks=len(plan.tasks),
            schedule=digest(target / "schedule.json"),
        ),
    )


def reopen(root, out):
    expected, _ = schedule(root, out)
    receipt = json.loads((out / "published.json").read_bytes())
    folder = out / "ready"
    path = folder / "schedule.json"
    manifest = json.loads(path.read_bytes())
    plan = Schedule(tuple(Entry(**row) for row in manifest["tasks"]))
    if (
        plan != expected
        or plan.identity != manifest["identity"]
        or plan.identity != receipt["identity"]
        or digest(path) != receipt["schedule"]
    ):
        raise ValueError("changed selected inventory")
    if {p.name for p in folder.iterdir()} != {
        "schedule.json",
        *(f"{r.identity}.npz" for r in plan.tasks),
    }:
        raise ValueError("unexpected inventory files")
    occupied = sum(p.stat().st_size for p in folder.iterdir())
    if occupied != receipt["occupied"] or occupied > CAP:
        raise ValueError("changed inventory size")
    return plan


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    publish(args.root, args.out)
