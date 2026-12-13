"""Reconcile prepared-only source events directly against the original split ledgers."""

import argparse
import json
from pathlib import Path

from balance_batches import groups
from confirm import digest
from effective import write_csv
from numeric_delivery import BATCH, checked
from numeric_restart import SPLIT
from portfolio import ledger
from split_delivery import pinned, standalone


def reconcile(events, ids):
    actual = [
        (r["exposure"], r["task_id"], r["targets"]) for r in events if r["event"] == "consumed"
    ]
    if actual != [(i, key, 410) for i, key in enumerate(ids)]:
        raise ValueError("unmatched consumption")


def batches(keys):
    for_size = []
    for size in (4, 8, 16, 32):
        for mode, window in (("ordered", size), ("within32", 32), ("pool", len(keys))):
            sizes = groups(keys, size, window)
            for_size.append(
                dict(
                    size=size,
                    mode=mode,
                    groups=len(sizes),
                    singletons=sizes.count(1),
                    full=sizes.count(size),
                    max_group=max(sizes),
                )
            )
    return for_size


def audit(root, folder, j):
    ids = [
        r["identity"]
        for block in (j, j + 1)
        for r in pinned(block, root / f"paired{block}/primary-delivery.csv")
        if r["delivered"] == "1"
    ]
    publication = json.loads((folder / "published.json").read_bytes())
    plan = standalone(folder, publication["schedule"])
    if publication["first"] != j or ids != [item.identity for item in plan.tasks]:
        raise ValueError("changed publication order")
    keys = []
    for item in plan.tasks:
        view = checked(folder / "ready", item).predictor_view()
        keys.append((view.context_count, len(view.query_ids), len(view.features), view.task_type))
    widths = [k[2] for k in keys]
    receipt = json.loads((folder / "restart.json").read_bytes())
    checkpoint = folder / "cursor.json"
    if (
        digest(checkpoint) != receipt["checkpoint"]
        or json.loads(checkpoint.read_bytes())["cursor"] != SPLIT
        or receipt["interruption"] != SPLIT
        or receipt["pending_replayed"] != BATCH
        or receipt["source_acknowledged"] != len(ids)
        or receipt["targets"] != 410 * len(ids)
    ):
        raise ValueError("changed recovery receipt")
    events = {}
    for mode in ("baseline", "interrupt", "resume"):
        path = folder / mode / "events.jsonl"
        if digest(path) != receipt["events"][mode]:
            raise ValueError("changed source events")
        events[mode] = list(ledger(path))
    reconcile(events["baseline"], ids)
    reconcile(events["interrupt"], ids[:SPLIT])
    reconcile(events["interrupt"] + events["resume"], ids)
    for mode, start, end in (
        ("interrupt", 0, SPLIT + BATCH),
        ("resume", SPLIT, len(ids)),
        ("baseline", 0, len(ids)),
    ):
        delivered = [
            (r["exposure"], r["task_id"]) for r in events[mode] if r["event"] == "delivered"
        ]
        if delivered != list(enumerate(ids[start:end], start)):
            raise ValueError("changed delivered sequence")
    return (
        ids,
        keys,
        dict(
            min_width=min(widths),
            max_width=max(widths),
            narrow=sum(w < 5 for w in widths),
            wide=sum(w > 64 for w in widths),
            shapes=len(set(keys)),
            first=j,
            episodes=len(ids),
            occupied=publication["occupied"],
            seconds=publication["seconds"],
            schedule=publication["schedule"],
            restart=digest(folder / "restart.json"),
            targets=receipt["targets"],
            baseline_peak=receipt["baseline"]["peak"],
            resume_peak=receipt["resume"]["peak"],
        ),
    )


def run(root, out):
    seen = set()
    rows = []
    projections = []
    for j in range(48, 64, 2):
        ids, keys, row = audit(root, root / f"split-final-{j}", j)
        if seen.intersection(ids):
            raise ValueError("repeated inventory")
        seen.update(ids)
        rows.append(row)
        projections.extend(dict(first=j, **r) for r in batches(keys))
    out.mkdir()
    write_csv(out / "receipts.csv", rows)
    write_csv(out / "batches.csv", projections)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    run(args.root, args.out)
