"""Recover labeled rows of a synthetic cycle for offline checks on the host.

Regenerate accepted addresses only, maintaining every sibling relationship.
Verify the full model input, including its labels and normalization, before
writing a group. No queries are saved. This is not a throughput experiment.
"""

import argparse
import hashlib
import json
from dataclasses import fields
from pathlib import Path
from unittest.mock import patch

import numpy as np
from graph_supply import graph, input_replay, observation, plan, reuse, source
from graph_supply.demand import context_size
from graph_supply.transport import Batch

from . import soak


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def rebuild(case, group, accepted, expected, *, producer=None):
    ready = {}
    labeled = {}
    metadata = {}
    prepare = source.prepare

    def capture(x, y, levels, classes, context):
        if context != context_size(group.rows) or len(levels) != group.width:
            raise ValueError("unexpected labeled shape")
        if slot in labeled:
            raise ValueError("repeated preparation")
        labeled[slot] = (x[:context].copy(), y[:context].copy(), levels)
        return prepare(x, y, levels, classes, context)

    # In this isolated process capture the original schema and values just
    # before model packing. The sampler still runs the actual packing code.
    with patch.object(source, "prepare", capture):
        for bundle in case.bundles(group):
            emit = reuse.Producer(observe=True) if producer is None else producer()
            try:
                for slot in bundle.slots:
                    record = accepted[slot]
                    cls = (
                        plan.Sibling
                        if "origin" in record
                        else plan.Match
                        if "eligible" in record
                        else plan.Job
                    )
                    job = cls(**{f.name: record[f.name] for f in fields(cls)})
                    item, stats = emit(job, width=group.width)
                    if item is None or stats["status"] != "accepted":
                        raise ValueError(
                            f"changed admission on slot {slot} at address {job.address}"
                        )
                    ready[slot] = item
                    metadata[slot] = dict(
                        slot=slot,
                        classes=job.classes,
                        address=job.address,
                        location=item.location,
                        scale=item.scale,
                    )
            finally:
                emit.close()
    ordered = tuple(metadata[s] for s in group.slots)
    packed = Batch(
        *[
            np.stack([getattr(ready[s], key) for s in group.slots])
            for key in ("values", "support", "labels")
        ],
        ordered,
    )
    packed.check(len(group.slots), group.rows, group.width)
    input_replay.digest(packed, expected=expected)
    result = {
        name: np.stack([labeled[s][i] for s in group.slots])
        for i, name in enumerate(("values", "targets", "levels"))
    }
    return dict(
        result, slots=np.asarray(group.slots), classes=np.asarray([r["classes"] for r in ordered])
    )


def extract(trace, out):
    series = soak.cycle(observation.RECIPE, 2, 96)
    out.mkdir(exist_ok=False, parents=True)
    soak.audit(series, trace, out)
    accepted = {}
    expected = {}
    for r in soak.stream(trace):
        if r["section"] == "attempt" and r["status"] == "accepted":
            accepted[r["slot"]] = r
        if r["section"] == "update":
            expected[r["gid"]] = r["input_sha256"]
    seen = 0
    with (out / "groups.jsonl").open("x") as f:
        for i, g in enumerate(series.groups):
            data = rebuild(series.cases[0], g, accepted, expected[i])
            path = out / f"support-{i}.npz"
            with path.open("xb") as h:
                np.savez(h, **data)
            row = dict(
                gid=i, tables=len(g.slots), input_sha256=expected[i], context_sha256=digest(path)
            )
            print(json.dumps(row), file=f, flush=True)
            seen += len(g.slots)
            print(
                f"stage=contexts group={i + 1}/{len(series.groups)} verified={seen}/10000",
                flush=True,
            )
    if seen != 10000:
        raise ValueError("incomplete recovered contexts")
    with (out / "receipt.json").open("x") as f:
        json.dump(dict(tables=seen, trace=digest(trace), groups=digest(out / "groups.jsonl")), f)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("upstream", "trace", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    args = p.parse_args()
    graph.install(args.upstream)
    extract(args.trace, args.out)
