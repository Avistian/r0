"""What survived graph generation, before making four windows out of each table?"""

import argparse
import sys
from collections import Counter, defaultdict
from pathlib import Path

from audit_typed_graph import stream
from context_study import read
from encoding_study import save
from graph_holdout import separate
from graph_pool import collect, published
from mixture367.typed_schedule import KEYS
from official_reference import no_network
from replay_origins import sha


def requested(k):
    if k == 0:
        return "continuous"
    if 2 <= k <= 9:
        return "2-9"
    if 10 <= k <= 32:
        return "10-32"
    if k in (64, 128, 192, 320):
        return str(k)
    raise ValueError("unexpected level ceiling")


def observed(k):
    if k is None:
        return "dropped"
    if not k:
        return "continuous"
    if k == 2:
        return "two"
    for upper, label in ((9, "3-9"), (32, "10-32"), (128, "33-128"), (256, "129-256")):
        if k <= upper:
            return label
    return "257+"


def describe(records):
    """Count only selected addresses, including their earlier failed proposals."""
    classes = defaultdict(Counter)
    levels = defaultdict(Counter)
    columns = categorical = above = 0
    for row, req in records:
        kept, counts = row["kept"], row["levels"]
        if (
            not kept
            or len(kept) != len(counts)
            or kept != sorted(set(kept))
            or kept[0] < 0
            or kept[-1] >= len(req.levels)
        ):
            raise ValueError("different retained features")
        visible = dict(zip(kept, counts, strict=True))
        for j, k in enumerate(req.levels):
            n = visible.get(j)
            if j in visible and (type(n) is not int or (n != 0 if k == 0 else not 2 <= n <= k)):
                raise ValueError("different retained features")
            levels[requested(k)][observed(n)] += 1
        columns += len(kept)
        categorical += sum(n > 0 for n in counts)
        above += sum(n > 32 for n in counts)
        group = classes[req.classes]
        group.update(
            tables=1,
            proposals=req.attempt + 1,
            first=int(req.attempt == 0),
            with_categories=int(any(counts)),
            with_above_32=int(max(counts) > 32),
        )
        group["maximum"] = max(group["maximum"], req.attempt + 1)
    return dict(
        columns=columns,
        categorical=categorical,
        above_32=above,
        attempts=sum(g["proposals"] for g in classes.values()),
        classes=classes,
        levels=levels,
    )


def earlier(root):
    header, outcomes, records = stream(root)
    raw = sha((root / "selection.jsonl").read_bytes())
    audit = read(root.with_suffix(".json"))
    if (
        header != audit["header"]
        or outcomes != audit["outcomes"]
        or raw != audit["selection_sha256"]
        or len(records) != audit["accepted"]["tables"]
    ):
        raise ValueError("different sample")
    return records, raw


def reconcile(records, expected):
    info = describe(records)
    classes = info["classes"].values()
    if (
        len(records) != expected["tables"]
        or info["columns"] != expected["features"]
        or info["categorical"] != expected["categorical_features"]
        or info["above_32"] != expected["above_32"]
        or sum(g["with_categories"] for g in classes) != expected["categorical_tables"]
        or sum(g["with_above_32"] for g in classes) != expected["above_32"]
    ):
        raise ValueError("inconsistent table, column or category counts")
    return info


def replacements(previous, revised):
    """Count only assigned slots. Omit the unassigned part of the last block."""
    by_task = Counter()
    by_fraction = Counter()
    total = extra = 0
    sizes, windows = [], []
    for (before, a), (after, b) in zip(previous, revised, strict=True):
        if (
            (a.slot, a.task, a.classes, a.width, a.quarters)
            != (b.slot, b.task, b.classes, b.width, b.quarters)
            or b.attempt < a.attempt
            or (a.attempt == b.attempt) != (before["sha256"] == after["sha256"])
        ):
            raise ValueError("changed assigned cell or unexplained replacement")
        n, *parts = after["support_distinct"]
        sizes.append(n)
        windows.extend(parts)
        if b.attempt > a.attempt:
            total += 1
            extra += b.attempt - a.attempt
            by_task[b.task] += 1
            by_fraction[b.quarters] += 1
    return dict(
        tables=len(sizes),
        replaced=total,
        extra_proposals=extra,
        by_task=by_task,
        by_quarters=by_fraction,
        minimum_distinct=min(sizes),
        minimum_distinct_per_window=min(windows),
    )


def study(root, pilot):
    if pilot:
        records, raw = earlier(root / "graph-fresh")
        audit = read(root / "graph-fresh.json")
        key = dict(selection_sha256=raw)
    else:
        audit, rows = published(root / "typed-10000")
        screened = "diversity_driver" in audit["program"]
        selected, proof = collect(root / ("graph-diverse" if screened else "graph-candidate"))
        if any(
            audit[k] != proof[k] for k in ("logs", "proposals", "program", "overflow_drivers")
        ) or audit.get("parents") != proof.get("parents"):
            raise ValueError("different generator logs")
        records = []
        for (_, row, req), source in zip(selected, rows, strict=True):
            if (
                any(row[k] != source[k] for k in (*KEYS, "active", "task_type"))
                or req.slot != source["slot"]
                or req.seed != source["seed"]
            ):
                raise ValueError("different selection for the training index")
            records.append((row, req))
        held, development = earlier(root / "graph-held")
        other = {}
        training = list(rows)
        for tag in ("graph-probe3", "graph-fresh"):
            batch, other[tag] = earlier(root / tag)
            training.extend(row for row, _ in batch)
        if len({r[k] for r in training for k in KEYS}) != len(training) * len(KEYS):
            raise ValueError("overlap with earlier training graphs")
        separate(held, training)
        key = dict(
            index_sha256=audit["index_sha256"],
            held_sha256=development,
            earlier_sha256=other,
            other_training_tables=len(training) - len(rows),
            development_tables=len(held),
        )
        if screened:
            initial, _ = collect(root / "graph-candidate")
            key["diversity"] = replacements([(r, p) for _, r, p in initial], records)
            extended, other["graph-extended-1"] = earlier(root / "graph-extended-1")
            separate(held, [r for r, _ in extended])
            if {r[k] for r, _ in extended for k in KEYS} & {r[k] for r in rows for k in KEYS}:
                raise ValueError("overlap with the revised pilot")
            key["revised_pilot_tables"] = len(extended)
    return dict(
        diagnostic_only=True,
        split="synthetic training",
        **key,
        **reconcile(records, audit["accepted"]),
    )


if __name__ == "__main__":
    sys.addaudithook(no_network)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    save(args.out, study(args.root, args.pilot))
