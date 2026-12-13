"""Publish a capped pair of complete public revised-split inventories for prepared delivery."""

import argparse
import hashlib
import json
import tempfile
import time
from pathlib import Path

from verify_split_profile import read, sha

from r0.modules.delivery import read_compact_episode, read_episode, write_episode
from r0.modules.generation import TrainingMixture

CAP = 600 * 2**20


def selected(inventory):
    # The prepared source consumes proposal order, independent of ranking output order.
    addresses = set(inventory.delivered_addresses)
    return [draw for draw in inventory.draws if draw.address in addresses]


def rank(plan, raw, library, block, workers):
    requests = plan.inventory_requests(block)
    bank = {r.address: read(raw / str(block), r) for r in requests}
    return plan.ranked_inventory(block, bank, library=library, workers=workers)


def export(stage, draw, remaining):
    identity = draw.table.identity
    path = stage / f"{identity}.npz"
    if path.exists():
        raise ValueError("duplicate task")
    episode = draw.table.episode()
    write_episode(path, episode, available_bytes=remaining)
    compact = read_compact_episode(path)
    if (
        read_episode(path) != episode
        or compact.episode_id != identity
        or compact.source_task_id != identity
        or compact.context_count != 614
        or len(compact.query_ids) != 410
    ):
        raise ValueError("changed transport")
    return dict(identity=identity, stratum=draw.family, sha256=sha(path), size=path.stat().st_size)


def prepare(raw, library, out, first, workers, *, feasible_wide=False):
    start = time.monotonic()
    plan = TrainingMixture("revised-split", core="official", feasible_wide=feasible_wide)
    out.mkdir()
    with tempfile.TemporaryDirectory(dir=out) as name:
        stage = Path(name)
        tasks = []
        occupied = 0
        sources = set()
        for block in (first, first + 1):
            inventory = rank(plan, raw, library, block, workers)
            if sources.intersection(inventory.source_hashes):
                raise ValueError("shared sources between blocks")
            sources.update(inventory.source_hashes)
            rows = selected(inventory)
            if len(rows) != 1008:
                raise ValueError("incomplete delivery")
            for draw in rows:
                task = export(stage, draw, CAP - occupied)
                occupied += task["size"]
                tasks.append(task)
            del inventory, rows
        body = dict(recipe=plan.identity, tasks=tasks)
        identity = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
        manifest = dict(identity=identity, recipe=plan.identity, first=first, tasks=tasks)
        encoded = (json.dumps(manifest, indent=1) + "\n").encode()
        occupied += len(encoded)
        if occupied > CAP:
            raise ValueError("schedule exceeds publication cap")
        (stage / "schedule.json").write_bytes(encoded)
        receipt = dict(
            identity=identity,
            recipe=plan.identity,
            first=first,
            occupied=occupied,
            workers=workers,
            tasks=len(tasks),
            cap=CAP,
            schedule=sha(stage / "schedule.json"),
            seconds=time.monotonic() - start,
        )
        (out / "published.json").write_text(json.dumps(receipt, indent=1) + "\n")
        stage.rename(out / "ready")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("raw", "library", "out"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--first", type=int, default=48)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--feasible-wide", action="store_true")
    prepare(**vars(parser.parse_args()))
