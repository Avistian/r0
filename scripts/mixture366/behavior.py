"""Post-selection sensitivity to predictive difficulty using the frozen synthetic probes."""

import argparse
import json
from pathlib import Path

import numpy as np
from confirm import read
from report import KEYS, TASKS
from scipy.spatial import cKDTree

PROBES = ("gbdt", "trees", "linear", "nearest")


def compare(panel, task):
    profiles = {
        name: [r for r in rows if r["accepted"] and r["task"] == task]
        for name, rows in panel.items()
    }
    size = min(map(len, profiles.values()))
    out = {}
    matrix = {}
    for name, rows in profiles.items():
        pred = np.array([[r["scores"][n] for n in PROBES] for r in rows])
        out[name] = dict(
            n=len(rows),
            median=np.median(pred, axis=0).tolist(),
            linear_close=float(np.mean(pred[:, 2] >= pred[:, 0] - 0.05)),
        )
        x = np.array([[r["features"][k] for k in KEYS] for r in rows])
        matrix[name] = np.column_stack((x, np.clip(pred, -1, 1)))
    for kind, start in (("behavior", len(KEYS)), ("joint", 0)):
        values = {name: [] for name in profiles}
        for seed in range(366, 386):
            matched = {
                name: x[np.random.default_rng(seed).permutation(len(x))[:size], start:]
                for name, x in matrix.items()
            }
            a = matched["narrow/anchor"]
            floors = [1, 0.01, 0.01, 0.01, 0.01, 0.001, 0.01, 0.001] + [0.01] * 4
            scale = np.maximum(a.std(0), floors[start:])
            radius = cKDTree(a / scale).query(a / scale, k=4)[0][:, 3]
            for name, b in matched.items():
                values[name].append(
                    float(np.mean(cKDTree(b / scale).query(a / scale)[0] <= radius))
                )
        for name in profiles:
            out[name][kind] = float(np.median(values[name]))
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("narrow", type=Path)
    parser.add_argument("repeat", type=Path)
    args = parser.parse_args()
    panel = {
        "narrow/" + name: read(args.narrow, name)
        for name in ("anchor", "baseline", "paired", "compact", "diverse")
    }
    panel.update(
        {"repeat/" + name: read(args.repeat, name, 3600) for name in ("compact", "diverse")}
    )
    print(json.dumps({t: compare(panel, t) for t in TASKS}, indent=1))
