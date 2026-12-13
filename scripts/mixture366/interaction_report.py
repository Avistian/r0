"""Summarize interaction probes by task and family and retain the reference distribution."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from effective import write_csv
from joint_validation import BLOCKS, partition
from robust_report import save


def summarize(rows):
    valid = [r for r in rows if r["gain"] is not None]
    if not valid:
        return dict(
            n=len(rows),
            scored=0,
            additive=None,
            pairwise=None,
            median=None,
            q90=None,
            positive=None,
            negative=None,
        )
    gain = np.array([r["gain"] for r in valid])
    if not np.isfinite(gain).all() or not all(
        abs(r["pairwise"] - r["additive"] - r["gain"]) < 1e-10 for r in valid
    ):
        raise ValueError("invalid gains")
    return dict(
        n=len(rows),
        scored=len(valid),
        additive=float(np.median([r["additive"] for r in valid])),
        pairwise=float(np.median([r["pairwise"] for r in valid])),
        median=float(np.median(gain)),
        q90=float(np.quantile(gain, 0.9)),
        positive=float(np.mean(gain > 0.02)),
        negative=float(np.mean(gain < -0.02)),
    )


def run(root, out):
    groups = defaultdict(list)
    done = []
    for j in range(BLOCKS):
        path = root / f"bank{j}/interactions/samples.json"
        if not path.exists():
            continue
        phase, offsets = partition(j)
        profiles = json.loads(path.read_bytes())
        names = json.loads((root / f"bank{j}/audit/stats.json").read_bytes()).keys()
        if profiles.keys() != set(names) | {f"reference-{s}" for s in offsets}:
            raise ValueError("unmatched profiles")
        for name, rows in profiles.items():
            policy = "reference" if name.startswith("reference-") else name
            if len({r["identity"] for r in rows}) != 192:
                raise ValueError("duplicated sample")
            for task, n in [("classification", 128), ("regression", 64)]:
                subset = [r for r in rows if r["task"] == task]
                if len(subset) != n:
                    raise ValueError("incorrect sample size")
                groups[phase, policy, task, "all"].extend(subset)
                for r in subset:
                    groups[phase, policy, task, r["family"]].append(r)
        done.append(j)
    if not done:
        raise ValueError("no complete inventories")
    out.mkdir()
    records = [
        dict(phase=phase, policy=policy, task=t, family=f, **summarize(rows))
        for (phase, policy, t, f), rows in groups.items()
    ]
    for group in ("all", "families"):
        write_csv(
            out / f"{group}.csv", [r for r in records if (r["family"] == "all") == (group == "all")]
        )
    save(out / "blocks.json", dict(complete=done, missing=sorted(set(range(BLOCKS)) - set(done))))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    run(args.root, args.out)
