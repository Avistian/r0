"""Freeze an additional classifier and shape pairing on 24 development panels."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from confirm import digest
from joint_rank import classification
from joint_validation import DEVELOPMENT, partition
from robust_report import save
from shape_frontiers import KEYS
from shape_lock import lock
from shape_screen import GRID


def read_scores(rows, expected):
    result = {}
    for row in rows:
        key = tuple(int(row[k]) for k in (*KEYS, "policy"))
        if key in result:
            raise ValueError("duplicate grid key")
        scores = np.array(
            [[float(row[t]), float(row[t + "_q10"])] for t in ("classification", "regression")]
        )
        if not np.isfinite(scores).all() or scores.min() < 0 or scores.max() > 1:
            raise ValueError("invalid score")
        result[key] = tuple(map(float, scores.min(axis=1)))
    if result.keys() != expected:
        raise ValueError("incomplete grid")
    return result


def choose_weight(panels):
    if len(panels) != 2 * DEVELOPMENT:
        raise ValueError("need all development references")
    keys = sorted(k for k in set.intersection(*(set(p) for p in panels)) if min(k[:4]) > 0)
    if not keys:
        raise ValueError("no complete shape policy")
    margin = (np.asarray([[p[k] for k in keys] for p in panels]) - [0.85, 0.80]).min(axis=2)
    if not np.isfinite(margin).all():
        raise ValueError("invalid margin")
    passes = (margin >= 0).sum(axis=0)
    worst = margin.min(0)
    avg = margin.mean(0)
    # Stable ties prefer the unmodified classification rule.
    i = max(
        range(len(keys)), key=lambda i: (passes[i], worst[i], avg[i], -keys[i][-1], keys[i][:4])
    )
    return dict(
        primary=keys[i],
        common=len(keys),
        passing=int(passes[i]),
        worst=float(worst[i]),
        all_pass=bool(passes[i] == len(panels)),
        perfect=int((passes == len(panels)).sum()),
    )


def freeze(o):
    base = lock(o)
    settings = classification(o)
    if settings != json.loads((o / "clf.json").read_bytes()):
        raise ValueError("changed shortlist")
    files = {p: digest(o / p) for p in ("clf.json", "shape-lock.json")}
    panels = []
    for j in range(DEVELOPMENT):
        receipt = json.loads((o / f"cross{j}/receipt.json").read_bytes())
        feasible = set(GRID) - set(map(tuple, receipt["missing"]))
        expected = {(*k, int(i)) for k in feasible for i in settings}
        for seed in partition(j)[1]:
            path = o / f"weights{j}/{seed}.csv"
            files[str(path.relative_to(o))] = digest(path)
            with path.open() as stream:
                panels.append(read_scores(csv.DictReader(stream), expected))
    result = choose_weight(panels)
    result.update(
        files=files, quality=base["quality"], weights=settings[str(result["primary"][-1])]
    )
    dest = o / "weight-lock.json"
    if not dest.exists():
        save(dest, result)
    if json.loads(dest.read_bytes()) != json.loads(json.dumps(result)):
        raise ValueError("changed classifier choice")
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    result = freeze(p.parse_args().out)
    print({k: v for k, v in result.items() if k != "files"})
