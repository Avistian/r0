"""Resample the same evidence after selection. Never use real rows to optimize the mix."""

import argparse
import json
from pathlib import Path

import numpy as np
from confirm import read
from report import TASKS, support


def sensitivity(root, real):
    panel = {n: read(root, n) for n in ("baseline", "paired", "compact", "diverse")}
    anchor = read(root, "anchor")
    return resample(panel, anchor, real)


def resample(panel, anchor, real):
    runs = [support(panel, anchor, real, True, seed=i) for i in range(366, 466)]
    results = {}
    for name in panel:
        hits = [r[name]["classification"]["cc18_hits"] for r in runs]
        results[name] = dict(
            coverage={
                task: np.quantile(
                    [r[name][task]["coverage"] for r in runs], [0.05, 0.5, 0.95]
                ).tolist()
                for task in TASKS
            },
            hit_counts={key: sum(key in h for h in hits) for key in real},
            mean_hits=float(np.mean([len(h) for h in hits])),
            beats_native=sum(
                len(h) > len(r["baseline"]["classification"]["cc18_hits"])
                for h, r in zip(hits, runs, strict=True)
            ),
        )
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("real", type=Path)
    args = parser.parse_args()
    print(json.dumps(sensitivity(args.root, json.loads(args.real.read_bytes())), indent=1))
