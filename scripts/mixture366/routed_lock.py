"""Freeze the single-budget challenger before the reserved comparison."""

import argparse
import json
from pathlib import Path

import numpy as np
from confirm import digest
from joint_rank import classification
from joint_validation import DEVELOPMENT, partition
from report import TASKS
from robust_report import save
from routed_grid import GRID, NEIGHBORS, load


def grouped(panels):
    result = {}
    for key in sorted(set.intersection(*(set(p) for p in panels))):
        result.setdefault(key[:-1], []).append(key[-1])
    return result


def pick(clf, reg):
    if not clf or len(clf) != len(reg):
        raise ValueError("unmatched panels")
    left, right = grouped(clf), grouped(reg)
    best = None
    common = perfect = 0
    for shape in sorted(left.keys() & right.keys()):
        c = np.array([[p[(*shape, i)] for i in left[shape]] for p in clf]) - 0.85
        r = np.array([[p[(*shape, i)] for i in right[shape]] for p in reg]) - 0.80
        margins = np.minimum(c[:, :, None], r[:, None, :])
        if not np.isfinite(margins).all():
            raise ValueError("invalid margin")
        passes = (margins >= 0).sum(axis=0)
        worst = margins.min(axis=0)
        avg = margins.mean(axis=0)
        common += passes.size
        perfect += int((passes == len(clf)).sum())
        for i, k in enumerate(left[shape]):
            for j, h in enumerate(right[shape]):
                rank = (int(passes[i, j]), float(worst[i, j]), float(avg[i, j]), (*shape, k, h))
                if best is None or rank > best:
                    best = rank
    if best is None:
        raise ValueError("no feasible pairing")
    n, worst, mean, primary = best
    return dict(
        primary=primary,
        common=common,
        perfect=perfect,
        passing=n,
        panels=len(clf),
        all_pass=n == len(clf),
        worst=worst,
        mean=mean,
    )


def inspect_grid(o, blocks):
    settings = classification(o)
    panels = {t: [] for t in TASKS}
    files = {}
    counts = []
    allowed = [set(map(int, settings)), set(NEIGHBORS)]
    shapes = set(GRID)
    for j in range(blocks):
        root = o / f"route-grid{j}"
        receipt = root / "receipt.json"
        files[str(receipt.relative_to(o))] = digest(receipt)
        info = json.loads(receipt.read_bytes())
        _, stats = load(o, j)
        if (
            info["settings"] != settings
            or info["source"] != digest(o / f"route{j}/receipt.json")
            or info["counts"] != stats
        ):
            raise ValueError("different proposal or shortlist")
        counts.append(stats)
        for seed in partition(j)[1]:
            for task, labels in zip(TASKS, allowed, strict=True):
                path = root / f"{seed}-{task}.npz"
                if digest(path) != info["files"][path.name]:
                    raise ValueError("changed scores")
                with np.load(path, allow_pickle=False) as data:
                    keys = [tuple(map(int, k)) for k in data["keys"]]
                    scores = np.minimum(data["primary"], data["lower"])
                if (
                    not keys
                    or len(keys) != len(set(keys))
                    or any(k[:-1] not in shapes or k[-1] not in labels for k in keys)
                    or not np.isfinite(scores).all()
                    or scores.min() < 0
                    or scores.max() > 1
                ):
                    raise ValueError("invalid grid")
                panels[task].append(dict(zip(keys, scores, strict=True)))
    choice = pick(*(panels[t] for t in TASKS))
    et = min(s["clf_pass"] for s in counts) / 800
    weak = max(s["weak"] for s in counts) / 800
    return dict(
        **choice,
        et=et,
        weak=weak,
        quality=et >= 0.90 and weak <= 0.03,
        weights=settings[str(choice["primary"][-2])],
        files=files,
    )


def freeze(o):
    result = inspect_grid(o, DEVELOPMENT)
    path = o / "route-lock.json"
    if not path.exists():
        save(path, result)
    if json.loads(path.read_bytes()) != json.loads(json.dumps(result)):
        raise ValueError("changed routing lock")
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--preview", type=int, choices=range(1, DEVELOPMENT + 1))
    args = p.parse_args()
    choice = inspect_grid(args.out, args.preview) if args.preview else freeze(args.out)
    print({k: v for k, v in choice.items() if k != "files"})
