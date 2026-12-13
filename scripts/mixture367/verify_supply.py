"""Reconcile one local S1 packing trace with its frozen schedule, ledger and block costs."""

import argparse
import hashlib
import json
import math
import re
from collections import Counter
from pathlib import Path

from .producer_sizing import arm_supply, checked


def trace(events, ids, widths):
    delivered = consumed = batches = 0
    start = end = None
    wait = 0.0
    with events.open() as stream:
        for line in stream:
            row = json.loads(line)
            event = row["event"]
            if event == "batch_consumed":
                seconds = row["wait_seconds"]
                if (
                    row["datasets"] != 4
                    or delivered != 4 * (batches + 1)
                    or consumed != 4 * batches
                    or row["targets"] != 4096
                    or not 0 <= seconds <= row["finished"] - row["started"] + 1e-6
                    or (end is not None and row["started"] < end)
                ):
                    raise ValueError("invalid batch")
                if start is None:
                    start = row["started"]
                end = row["finished"]
                wait += seconds
                batches += 1
            if event not in ("delivered", "consumed"):
                continue
            index = delivered if event == "delivered" else consumed
            if (
                index >= len(ids)
                or row["exposure"] != index
                or row["key"] != ids[index]
                or row["task_id"] != ids[index]
                or row["targets"] != 1024
            ):
                raise ValueError("event order mismatch")
            if event == "delivered":
                if (
                    row["episode_id"] != ids[index]
                    or row["features"] != widths[index]
                    or row["rows"] != 4096
                    or row["context"] != 3072
                ):
                    raise ValueError("delivered shape mismatch")
                delivered += 1
            else:
                if consumed >= delivered or consumed >= 4 * batches:
                    raise ValueError("unacknowledged order")
                consumed += 1
    if (
        not delivered == consumed == len(ids) == 4 * batches
        or start is None
        or end is None
        or not math.isfinite(end - start)
        or end <= start
    ):
        raise ValueError("incomplete audit")
    return dict(
        audit_tables_s=delivered / (end - start),
        audit_wait_fraction=wait / (end - start),
        delivered=delivered,
        consumed=consumed,
        batches=batches,
        audit_seconds=end - start,
        events_sha256=hashlib.sha256(events.read_bytes()).hexdigest(),
    )


def context_labels(ready, row):
    """Distinguish observed training labels from the declared output vocabulary."""
    import numpy as np

    key = row["identity"]
    if not re.fullmatch("[0-9a-f]{64}", key):
        raise ValueError("invalid episode identity")
    path = ready / f"{key}.npz"
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != row["sha256"]:
            raise ValueError("episode digest mismatch")
        if not row["classes"]:
            return 0
        stream.seek(0)
        with np.load(stream, allow_pickle=False) as archive:
            meta = json.loads(archive["metadata"].tobytes())
    labels = meta["context_targets"]
    if (
        meta["episode_id"] != key
        or len(labels) != 3072
        or len(meta["classes"]) != row["classes"]
        or not set(labels) <= set(meta["classes"])
    ):
        raise ValueError("context label mismatch")
    return len(set(labels))


def mixture(ledger):
    for row in ledger:
        decision = row["decision"]
        if decision not in ("scheduled", "surplus", "refused", "unselected") or row[
            "accepted"
        ] is not (decision != "refused"):
            raise ValueError("inconsistent decision")
    rows = [r for r in ledger if r["decision"] == "scheduled"]
    return dict(
        accepted_families=Counter(r["family"] for r in ledger if r["accepted"]),
        refused_families=Counter(r["family"] for r in ledger if not r["accepted"]),
        families=Counter(r["family"] for r in rows),
        feature_cells=4096 * sum(r["active"] for r in rows),
    )


def reconcile(root, pin, rate):
    pool = root / "pool"
    published = pool / "published.json"
    supply = arm_supply(published, pin, rate)
    r = json.loads(checked(published, pin))
    if r["status"] != "READY" or r["seed"] != 36701:
        raise ValueError("expected ready S1 assembly")
    schedule = json.loads(checked(pool / "ready/schedule.json", r["schedule"]))
    ledger = list(map(json.loads, checked(pool / "selection.jsonl", r["ledger"]).splitlines()))
    if (
        len(ledger) != r["attempts"]
        or Counter(x["decision"] for x in ledger) != r["decisions"]
        or any(schedule[k] != r[k] for k in ("plan", "ledger", "recipe", "identity"))
    ):
        raise ValueError("ledger mismatch")
    rows = sorted((x for x in ledger if x["decision"] == "scheduled"), key=lambda x: x["slot"])
    ids = [x["identity"] for x in rows]
    widths = [x["active"] for x in rows]
    if (
        len(rows) != 10000
        or len(set(ids)) != 10000
        or len(schedule["tasks"]) != 10000
        or any(
            x["slot"] != i
            or not x["accepted"]
            or not x["selected"]
            or any(x[k] != schedule["tasks"][i][k] for k in ("identity", "sha256", "size"))
            for i, x in enumerate(rows)
        )
    ):
        raise ValueError("schedule mismatch")
    audit = root / "audit/result.json"
    packed = json.loads(audit.read_bytes())
    if (
        packed["status"] != "PACKED"
        or packed["publication"] != pin
        or packed["arm"] != r["arm"]
        or packed["widths"] != Counter(map(str, widths))
        or packed["launch_authorized"] is not False
    ):
        raise ValueError("packing mismatch")
    stats = trace(root / "audit/audit/events.jsonl", ids, widths)
    return dict(
        **supply,
        **stats,
        version="pilot-supply-audit-v1",
        schedule=r["schedule"],
        ledger=r["ledger"],
        packed_sha256=hashlib.sha256(audit.read_bytes()).hexdigest(),
        ready_bytes=r["occupied"],
        queries=r["examples"],
        decisions=r["decisions"],
        widths=packed["widths"],
        above_256=sum(w > 256 for w in widths),
        task_types=Counter(x["task_type"] for x in rows),
        **mixture(ledger),
        context_label_counts=Counter(context_labels(pool / "ready", row) for row in rows),
        launch_authorized=False,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--tables-s", required=True, type=float)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = reconcile(args.root, args.sha256, args.tables_s)
    with args.out.open("x") as stream:
        print(json.dumps(result, sort_keys=True, allow_nan=False, indent=2), file=stream)
