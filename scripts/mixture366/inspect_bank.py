"""Replay observed tensors and audit content reuse independently of address/recipe IDs."""

import argparse
import hashlib
import json
import multiprocessing as mp
from collections import Counter
from pathlib import Path

import numpy as np
from measure import raw
from report import PROFILES, load


def inspect(job):
    root, r = job
    name = r["profile"]
    info, table = raw(root, name, r["address"])
    if table is None:
        if info["error"] != r["error"]:
            raise ValueError("refusal drift")
        return {"error": r["error"]}
    if table.identity != r["identity"] or table.accepted != r["accepted"]:
        raise ValueError(f"replay drift {name}/{r['address']}")
    x, y = table.x, table.y
    h = hashlib.sha256(str((x.shape, table.classification)).encode())
    h.update(x.tobytes())
    h.update(y.tobytes())
    d = dict(
        content=h.hexdigest(),
        max_abs_x=float(np.nanmax(abs(x))),
        missing=float(np.isnan(x).mean()),
        accepted=table.accepted,
    )
    if table.classification:
        counts = Counter(y[: table.context].tolist())
        d.update(
            majority=max(counts.values()) / table.context,
            minority=min(counts.values()) / table.context,
            context_classes=len(counts),
            unseen_query=bool(set(y[table.context :]) - counts.keys()),
        )
    return d


def audit(root, out, workers):
    seen = set()
    report = {}
    with mp.get_context("fork").Pool(workers) as pool, (out / "observations.jsonl").open("x") as f:
        for name in (*PROFILES, "anchor", "i2"):
            rows = load(root, name)
            data = []
            for r, d in zip(rows, pool.imap(inspect, ((root, r) for r in rows)), strict=True):
                print(json.dumps(dict(profile=name, address=r["address"], **d)), file=f)
                if "content" in d:
                    data.append(d)
            hashes = {d["content"] for d in data}
            stats = dict(
                replayed=len(data),
                duplicates=len(data) - len(hashes),
                shared_with_previous=len(hashes & seen),
            )
            seen.update(hashes)
            for phase in ("before", "after"):
                selected = [d for d in data if phase == "before" or d["accepted"]]
                stats[phase] = {}
                for key in ("majority", "minority", "context_classes", "max_abs_x", "missing"):
                    v = [d[key] for d in selected if key in d]
                    if v:
                        stats[phase][key] = np.quantile(v, [0.05, 0.5, 0.95]).tolist()
                stats[phase]["unseen_query_tables"] = sum(
                    d.get("unseen_query", False) for d in selected
                )
            report[name] = stats
    (out / "observations.json").write_text(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()
    audit(args.root, args.out, args.workers)
