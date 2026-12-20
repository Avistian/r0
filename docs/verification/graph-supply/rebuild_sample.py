"""Reconstruct the first 40k batch stream and retain the second 10k supports.

Run in the verified generation environment at each trace's revision.
Use the archive's project imports via PYTHONPATH. This script can read a
closed first window while subsequent windows are still being prepared.
"""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
from graph_supply import graph, observation
from graph_supply_audit import contexts, soak

PLANS = {
    "control": "75d4c8dce7114f9a5b35ab2985dd819740e0eebdb997bef6d44f8a92c6220df0",
    "screened": "181b19ee8b37511531c4d5ffb5aae333104152efa980fc37637f82662081a05a",
}
FIRST = 10000
STOP = 20000


def first_window(plan, trace, variant):
    if contexts.digest(plan) != PLANS[variant]:
        raise ValueError("unrecognized inventory")
    records = list(map(json.loads, plan.read_bytes().splitlines()[:3]))
    source = soak.validate(records, 5, 96, recipe=observation.RECIPE)
    groups = source.groups[: source.ends[0]]
    if len(groups) != 305 or sum(len(g.slots) for g in groups) != 40000:
        raise ValueError("wrong first window")
    updates, accepted = {}, {}
    stamp = hashlib.sha256()
    with gzip.open(trace, "rb") as f:
        for line in f:
            stamp.update(line)
            row = json.loads(line)
            gid = row.get("gid")
            if gid is None or gid >= len(groups):
                continue
            if row["section"] == "update":
                group = groups[gid]
                if (
                    gid in updates
                    or tuple(row["slots"]) != group.slots
                    or row["addresses"] != [accepted[s]["address"] for s in group.slots]
                ):
                    raise ValueError("unmatched first-window group")
                updates[gid] = row
                if len(updates) == len(groups):
                    break
            if row["section"] == "attempt" and row["status"] == "accepted":
                slot = row["slot"]
                if (
                    slot in accepted
                    or slot not in groups[gid].slots
                    or (variant == "screened") != ("screen" in row)
                ):
                    raise ValueError("unmatched first-window task")
                accepted[slot] = row
    if set(updates) != set(range(len(groups))) or set(accepted) != set(range(40000)):
        raise ValueError("incomplete first window")
    return source.cases[0], groups, updates, accepted, stamp.hexdigest()


def run(plan, trace, variant, upstream, out):
    graph.install(upstream)
    case, groups, updates, accepted, prefix = first_window(plan, trace, variant)
    out.mkdir(parents=True, exist_ok=False)
    seen = set()
    with (out / "groups.jsonl").open("x") as log:
        for gid, group in enumerate(groups):
            expected = updates[gid]["input_sha256"]
            data = contexts.rebuild(case, group, accepted, expected)
            keep = (data["slots"] >= FIRST) & (data["slots"] < STOP)
            slots = data["slots"][keep].tolist()
            if slots:
                path = out / f"support-{gid}.npz"
                with path.open("xb") as f:
                    np.savez(f, **{k: v[keep] for k, v in data.items()})
                digest = contexts.digest(path)
            else:
                digest = None
            summary = dict(gid=gid, tables=len(slots), input_sha256=expected, context_sha256=digest)
            print(json.dumps(summary, sort_keys=True), file=log, flush=True)
            seen.update(slots)
            print(
                f"stage=verify groups={gid + 1}/{len(groups)} supports={len(seen)}/10000",
                flush=True,
            )
    if seen != set(range(FIRST, STOP)):
        raise ValueError("incomplete selected sample")
    receipt = dict(
        variant=variant,
        plan=PLANS[variant],
        prefix=prefix,
        batches=len(groups),
        verified=len(accepted),
        supports=len(seen),
        groups=contexts.digest(out / "groups.jsonl"),
    )
    with (out / "receipt.json").open("x") as f:
        json.dump(receipt, f, sort_keys=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("plan", "trace", "upstream", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--variant", choices=list(PLANS), required=True)
    run(**vars(p.parse_args()))
