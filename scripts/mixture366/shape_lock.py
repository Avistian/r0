"""Freeze the broad-support challengers before opening reserved inventories."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from confirm import digest
from joint_validation import DEVELOPMENT, partition
from robust_report import save
from shape_screen import GRID


def choose(panels):
    if len(panels) != 2 * DEVELOPMENT:
        raise ValueError("need all development references")
    keys = sorted(k for k in set.intersection(*(set(b) for b in panels)) if min(k) > 0)
    if not keys:
        raise ValueError("no complete shape policy")
    values = np.asarray([[p[k] for k in keys] for p in panels])
    if not np.isfinite(values).all():
        raise ValueError("invalid score")
    margin = (values - [0.85, 0.8]).min(axis=2)
    passes = (margin >= 0).sum(axis=0)
    worst = margin.min(axis=0)
    mean = margin.mean(axis=0)

    def rank(i):
        return (int(passes[i]), worst[i], mean[i], keys[i])

    i = max(range(len(keys)), key=rank)
    # Favor the largest balanced supplement among policies with the same pass count.
    j = max(range(len(keys)), key=lambda t: (int(passes[t]), min(keys[t]), sum(keys[t]), rank(t)))
    return dict(
        primary=keys[i],
        breadth=keys[j],
        all_pass=bool(passes[i] == len(panels)),
        passing=int(passes[i]),
        worst=float(worst[i]),
        common=len(keys),
    )


def lock(o):
    panels = []
    files = {}
    gates = []
    for j in range(DEVELOPMENT):
        folder = o / f"cross{j}"
        receipt = folder / "receipt.json"
        files[str(receipt.relative_to(o))] = digest(receipt)
        d = json.loads(receipt.read_bytes())
        counts = d["proposals"]
        if counts["attempts"] != 2400 or counts["scored"] != 2400 or counts["clf"] != 1600:
            raise ValueError("bad proposal volume")
        gates.append(counts["clf_pass"] >= 1440 and counts["weak"] <= 48)
        for seed in partition(j)[1]:
            path = folder / f"{seed}.csv"
            files[str(path.relative_to(o))] = digest(path)
            with path.open() as h:
                data = {
                    tuple(int(r[k]) for k in ("wide", "narrow", "masked", "tail")): tuple(
                        min(float(r[t]), float(r[t + "_q10"]))
                        for t in ("classification", "regression")
                    )
                    for r in csv.DictReader(h)
                }
            if len(data) != d["policies"] or set(data) != set(GRID) - set(map(tuple, d["missing"])):
                raise ValueError("unmatched grid")
            panels.append(data)
    result = choose(panels)
    result.update(files=files, quality=all(gates))
    dest = o / "shape-lock.json"
    if not dest.exists():
        save(dest, result)
    if json.loads(dest.read_bytes()) != json.loads(json.dumps(result)):
        raise ValueError("changed synthetic choice")
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    result = lock(p.parse_args().out)
    print(result["primary"], result["breadth"], result["all_pass"], result["quality"])
