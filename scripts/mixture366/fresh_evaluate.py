"""Fresh reference inputs never enter selection. Write each decision before any query probes."""

import hashlib
import json
import sys
import time
import warnings
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from measure import descriptors, scores
from prepare_public import rank
from response import native
from verify_split_profile import sha

from r0.modules.generation import TrainingMixture


def save(path, data):
    with path.open("x") as f:
        json.dump(data, f, allow_nan=False)
        f.write("\n")


def digest(values):
    return hashlib.sha256(json.dumps(values).encode()).hexdigest()


def assess(table, metric=True):
    return dict(
        identity=table.identity,
        classification=bool(table.classification),
        accepted=bool(table.accepted),
        reason=table.reason,
        width=table.x.shape[1],
        features=descriptors(table.x, table.context),
        gbdt=scores(table.x, table.y, table.context, table.classification)["gbdt"]
        if metric
        else None,
    )


def audit_draw(r):
    return dict(
        address=r.address, family=r.family, role=r.role, operation=r.operation, **assess(r.table)
    )


def audit_native(job):
    folder, idx, baseline = job
    info, x, y = native(folder, idx)
    table = TrainingMixture("reference", core="official").observe(idx, x, y)
    return dict(address=idx, source=info["sha256"], **assess(table, baseline))


def write_rows(path, rows):
    with path.open("x") as f:
        for record in rows:
            print(json.dumps(record, allow_nan=False), file=f)


def evaluate(y, j, library, workers):
    folder = y / "raw" / str(j)
    receipt = folder / "receipt.json"
    meta = json.loads(receipt.read_bytes())
    assert meta["block"] == j
    assert meta["attempts"] == 6000
    assert meta["first"] == 12000000 + 4800 * (j - 70)
    dest = y / "audit" / str(j)
    dest.mkdir(parents=True)
    if meta["errors"]:
        save(dest / "result.json", dict(block=j, refusal=meta["errors"]))
        return
    inventory = None
    results = {}
    for name in ("original", "feasible"):
        plan = TrainingMixture("revised-split", core="official", feasible_wide=name == "feasible")
        start = time.monotonic()
        try:
            candidate = rank(plan, y / "raw", library, j, workers)
        except ValueError as exc:
            if str(exc) not in (
                "insufficient accepted proposals for revised-split quotas",
                "insufficient accepted shape reservations for revised split",
            ):
                raise
            results[name] = dict(
                recipe=plan.identity, delivered=0, error=str(exc), seconds=time.monotonic() - start
            )
            continue
        if inventory is not None:
            assert candidate.source_hashes == inventory.source_hashes
            assert [(r.address, r.table.identity, r.table.accepted) for r in candidate.draws] == [
                (r.address, r.table.identity, r.table.accepted) for r in inventory.draws
            ]
        inventory = candidate
        ids = candidate.delivered_addresses
        assert len(set(ids)) == len(ids) == 1008
        assert Counter(d.role for d in candidate.delivered) == {0: 504, 1: 96, 2: 408}
        assert sum(d.table.classification for d in candidate.delivered) == 654
        assert all(d.table.accepted for d in candidate.delivered)
        results[name] = dict(
            recipe=plan.identity,
            delivered=len(ids),
            addresses=ids,
            seconds=time.monotonic() - start,
        )
    save(dest / "decisions.json", results)
    if inventory is None:
        save(dest / "result.json", dict(block=j, refusal="both selectors refused"))
        return
    first = meta["first"]
    with ProcessPoolExecutor(workers) as pool:
        pool_rows = list(pool.map(audit_draw, inventory.draws, chunksize=4))
        for row, h in zip(pool_rows, inventory.source_hashes, strict=True):
            row["source"] = h
        write_rows(dest / "candidate.jsonl", pool_rows)
        del inventory, candidate
        refs = []
        for k in range(4):
            start = first + 1200 * k
            jobs = [(folder, idx, bool(k % 2)) for idx in range(start, start + 1200)]
            rr = list(pool.map(audit_native, jobs, chunksize=4))
            write_rows(dest / f"panel{k}.jsonl", rr)
            refs.extend(r["source"] for r in rr)
    all_hashes = [r["source"] for r in pool_rows] + refs
    assert len(set(all_hashes)) == 6000
    assert digest(all_hashes) == meta["source_hash"]
    save(
        dest / "result.json",
        dict(block=j, files={p.name: sha(p) for p in dest.iterdir()}, receipt=sha(receipt)),
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    warnings.filterwarnings("ignore", message="X does not have valid feature names")
    y, lib = map(Path, sys.argv[1:3])
    for j in range(70, 86):
        evaluate(y, j, lib, 3)
        print(j, time.strftime("%H:%M:%S"), flush=True)
