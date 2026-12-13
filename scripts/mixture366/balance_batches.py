"""Count compatible tensor groups, keeping optimizer windows and episode identities fixed."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

from confirm import digest
from effective import write_csv
from portfolio import ledger

from r0.modules.delivery import read_compact_episode


def groups(keys, size, window):
    result = []
    for start in range(0, len(keys), window):
        part = keys[start : start + window]
        for n in Counter(part).values():
            full, left = divmod(n, size)
            result.extend([size] * full)
            if left:
                result.append(left)
    if sum(result) != len(keys):
        raise ValueError("lost task")
    return result


def run(root, seed):
    storage = root / f"storage-{seed}"
    plans = json.loads((storage / "plans.json").read_bytes())
    views = {}
    for r in ledger(storage / "trace.jsonl"):
        if r["accepted"]:
            path = storage / "spool" / f"{r['address']}.npz"
            if digest(path) != r["sha256"]:
                raise ValueError("changed episode")
            item = read_compact_episode(path)
            if item.episode_id != r["identity"]:
                raise ValueError("changed identity")
            v = item.predictor_view()
            views[item.episode_id] = (
                v.context_count,
                len(v.query_ids),
                len(v.features),
                v.task_type,
            )
    results = []
    for name, p in plans.items():
        path = root / str(seed) / f"regular-{name}-delivery.csv"
        if digest(path) != p["delivery"]:
            raise ValueError("changed inventory")
        with path.open() as stream:
            keys = [views[r["identity"]] for r in csv.DictReader(stream) if int(r["delivered"])]
        if len(keys) != 1008:
            raise ValueError("wrong delivery size")
        for size in (4, 8, 16, 32):
            for mode, window in (("ordered", size), ("within32", 32), ("inventory", 1008)):
                g = groups(keys, size, window)
                results.append(
                    dict(
                        policy=name,
                        size=size,
                        mode=mode,
                        shapes=len(set(keys)),
                        groups=len(g),
                        singletons=g.count(1),
                        full=g.count(size),
                        mean=round(len(keys) / len(g), 4),
                        max_group=max(g),
                    )
                )
    write_csv(storage / "batches.csv", results)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("seed", type=int, choices=(37010, 37030))
    args = p.parse_args()
    run(args.root, args.seed)
