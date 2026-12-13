"""Combine the wide class schedule with synthetic classifier rankings."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from allocation import FLOORS, matrix, measure
from class_audit import verified
from confirm import digest
from effective import validate, write_csv
from joint_rank import classification
from joint_validation import DEVELOPMENT, partition
from report import summary
from robust_report import save
from shape_frontiers import KEYS
from shape_screen import GRID, bank
from shape_weights import selection
from weight_lock import choose_weight, read_scores


def choose(panels):
    return choose_weight([{k: v for k, v in p.items() if k[0] >= 48} for p in panels])


def inventory(o, w, j):
    offsets, panels, base, wide, shape = bank(o, w, j)
    revised = verified(o, j, wide)
    validate(base + revised + shape)
    return offsets, panels, base, revised, shape


def screen(o, w, j):
    data = inventory(o, w, j)
    offsets, panels, pool, choices, by_policy = selection(o, w, j, inventory=data)
    raw = summary([dict(r, delivered=False) for part in data[2:] for r in part])
    folder = o / f"dense-grid{j}"
    folder.mkdir()
    selected = [(m, k) for m, k in enumerate(choices) if k[0] >= 48 and min(k) > 0]
    keys = [(*k, int(label)) for label in by_policy for _, k in selected]
    ids = np.stack([p[m] for p in by_policy.values() for m, _ in selected])
    files = {}
    for seed, (a, b) in zip(offsets, panels, strict=True):
        target = [r for r in a if r["accepted"] and r["task"] == "classification"]
        n = min(len(target), sum(r["accepted"] and r["task"] == "classification" for r in b), 672)
        x = measure(matrix(target, False), matrix(pool, False), ids, n, FLOORS)
        prior = o / f"cross{j}/{seed}.csv"
        files[str(prior.relative_to(o))] = digest(prior)
        # Reuse the unchanged regression component at identical reservations.
        with prior.open() as stream:
            reg = {tuple(int(r[k]) for k in KEYS): r for r in csv.DictReader(stream)}
        scores = []
        for key, row in zip(keys, x, strict=True):
            original = reg[key[:4]]
            scores.append(
                dict(
                    zip((*KEYS, "policy"), key, strict=True),
                    classification=row[0],
                    classification_q10=np.quantile(row, 0.1),
                    regression=original["regression"],
                    regression_q10=original["regression_q10"],
                )
            )
        path = folder / f"{seed}.csv"
        write_csv(path, scores)
        files[str(path.relative_to(o))] = digest(path)
        print(j, seed, len(keys), flush=True)
    save(
        folder / "receipt.json",
        dict(
            files=files,
            counts=raw,
            classes=digest(o / f"classes{j}/receipt.json"),
            missing=[k for k in GRID if k not in choices],
        ),
    )


def freeze(o):
    panels = []
    settings = classification(o)
    files = {}
    quality = True
    for j in range(DEVELOPMENT):
        folder = o / f"dense-grid{j}"
        receipt = folder / "receipt.json"
        files[str(receipt.relative_to(o))] = digest(receipt)
        info = json.loads(receipt.read_bytes())
        if digest(o / f"classes{j}/receipt.json") != info["classes"] or any(
            digest(o / k) != v for k, v in info["files"].items()
        ):
            raise ValueError("changed paired pilot")
        counts = info["counts"]
        if counts["attempts"] != 2400 or counts["scored"] != 2400 or counts["clf"] != 1600:
            raise ValueError("changed volume")
        quality = quality and counts["clf_pass"] >= 1440 and counts["weak"] <= 48
        available = set(GRID) - set(map(tuple, info["missing"]))
        expected = {(*k, int(i)) for k in available if k[0] >= 48 and min(k) > 0 for i in settings}
        for seed in partition(j)[1]:
            with (folder / f"{seed}.csv").open() as stream:
                panels.append(read_scores(csv.DictReader(stream), expected))
    result = choose(panels)
    result.update(files=files, quality=quality, weights=settings[str(result["primary"][-1])])
    dest = o / "dense-lock.json"
    if not dest.exists():
        save(dest, result)
    if json.loads(dest.read_bytes()) != json.loads(json.dumps(result)):
        raise ValueError("changed dense choice")
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("numeric", type=Path)
    p.add_argument("--block", type=int, choices=range(DEVELOPMENT))
    args = p.parse_args()
    if args.block is None:
        print({k: v for k, v in freeze(args.out).items() if k != "files"})
    else:
        screen(args.out, args.numeric, args.block)
