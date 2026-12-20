"""Cross-check the online shortcut rule against the offline #367 implementation."""

import argparse
import csv
import gzip
import hashlib
import json
from collections import Counter
from pathlib import Path

from graph_supply import support_screen
from graph_supply_audit import contexts, replacements, shortcuts
from graph_supply_audit import quality_cycle as cycle

GROUPS = {
    "control": "e8c4e5276dc84925e9c57e8d8efd2c8ca5e651d46ed65356e34e4c02ad136a64",
    "screened": "4ff1a6d28f0bdfc54aaa39ac11ffacaf8f4eab40da91a1d5884a7fc74f4f6794",
}


def run(folder, trace):
    receipt = json.loads((folder / "receipt.json").read_bytes())
    log = folder / "groups.jsonl"
    version = receipt["variant"]
    if GROUPS[version] != contexts.digest(log) or receipt["groups"] != GROUPS[version]:
        raise ValueError("unmatched support archive")
    jobs = {}
    updates = {}
    prefix = hashlib.sha256()
    with gzip.open(trace, "rb") as f:
        for line in f:
            prefix.update(line)
            row = json.loads(line)
            if row.get("gid", 305) >= 305:
                continue
            if row["section"] == "update":
                updates[row["gid"]] = row
                if len(updates) == 305:
                    break
            if row["section"] == "attempt" and row["status"] == "accepted":
                jobs[row["slot"]] = row
    if len(jobs) != 40000 or prefix.hexdigest() != receipt["prefix"]:
        raise ValueError("wrong first window")
    counts = Counter()
    seen = set()
    stamp = hashlib.sha256()
    for record in map(json.loads, log.read_bytes().splitlines()):
        update = updates[record["gid"]]
        slots = [s for s in update["slots"] if 10000 <= s < 20000]
        if len(slots) != record["tables"]:
            raise ValueError("different support count")
        if not slots:
            continue
        for slot, x, y, levels in cycle.samples(folder, record, dict(update, slots=slots), jobs):
            row = jobs[slot]
            k = row["classes"]
            addr = row["address"]
            expected = shortcuts.inspect(
                x, y, k, levels, key=cycle.key(slot, addr), slot=slot, support=len(y)
            )
            choice = replacements.decision(expected) if k in (0, 2) else "not_scored"
            old = dict(screen=choice)
            if choice in ("simple", "two_level"):
                old.update(confirmation=expected["confirmed"], shuffled=expected["shuffled"])
            got = support_screen.decide(x, y, levels, classes=k, slot=slot, address=addr)
            if old != got or slot in seen:
                raise ValueError(f"{slot} ({k}) {got}!={old}")
            if version == "screened" and row["screen"] != choice:
                raise ValueError("different admission status")
            stamp.update(json.dumps([slot, addr, got], sort_keys=True, allow_nan=False).encode())
            counts[choice] += 1
            if got.get("confirmation"):
                counts["confirmed"] += 1
            seen.add(slot)
    if seen != set(range(10000, 20000)):
        raise ValueError("missing support")
    return dict(
        variant=version,
        version=support_screen.VERSION,
        supports=len(seen),
        **{a: counts[a] for a in ("simple", "confirmed", "two_level", "retained", "not_scored")},
        differences=0,
        decision_sha256=stamp.hexdigest(),
        groups_sha256=GROUPS[version],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("control", "original_trace", "screened", "screened_trace", "out"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    control = run(args.control, args.original_trace)
    print(control, flush=True)
    tested = run(args.screened, args.screened_trace)
    print(tested, flush=True)
    with args.out.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, control, lineterminator="\n")
        writer.writeheader()
        writer.writerows((control, tested))


if __name__ == "__main__":
    main()
