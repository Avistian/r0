"""Reconcile synthetic history ranking on paired panels and freeze one challenger."""

import argparse
import csv
import json
from pathlib import Path

import exposure
import numpy as np
import single
import stratified
from allocation import FLOORS, matrix, measure
from confirm import digest
from dense import inventory
from effective import write_csv
from historical import SETTINGS, SHAPES, history, options
from joint_validation import DEVELOPMENT, partition
from report import TASKS, summary
from robust_report import save
from routed_lock import pick
from shape_frontiers import KEYS


def prior(o, w, j, data):
    hashes = set((o / f"bank{j}/hashes").read_text().splitlines())
    hashes.update(r["sha256"] for rows in data[1:] for r in rows)
    return history(w, hashes)


def screen(o, w, j, *, small=False, shifted=False, balanced=False):
    shifted = shifted or balanced
    variant = stratified if balanced else exposure if shifted else single
    small = small or shifted
    prefix = "balanced" if balanced else "exposure" if shifted else "single" if small else "history"
    fields = (*KEYS, "native", "label") if small else (*KEYS, "label")
    offsets, panels, *data = (variant.inventory if small else inventory)(o, w, j)
    reference, files = prior(o, w, j, data)
    folder = o / f"{prefix}-grid{j}"
    folder.mkdir()
    raw = [dict(r, delivered=False) for rows in data for r in rows]
    counts = summary(raw)
    hashes = {}
    for task in TASKS:
        choices = (variant.options if small else options)(data, reference, task)
        pool = [r for r in raw if r["accepted"] and r["task"] == task]
        lookup = {r["address"]: i for i, r in enumerate(pool)}
        ids = np.array([[lookup[r["address"]] for r in rows] for rows in choices.values()])
        for seed, (a, b) in zip(offsets, panels, strict=True):
            target = [r for r in a if r["accepted"] and r["task"] == task]
            n = min(len(target), sum(r["accepted"] and r["task"] == task for r in b), ids.shape[1])
            x = measure(matrix(target, False), matrix(pool, False), ids, n, FLOORS)
            rows = [
                dict(
                    zip(fields, key, strict=True),
                    primary=row[0],
                    lower=np.quantile(row, 0.1),
                )
                for key, row in zip(choices, x, strict=True)
            ]
            path = folder / f"{seed}-{task}.csv"
            write_csv(path, rows)
            hashes[path.name] = digest(path)
            print(j, seed, task, len(rows), flush=True)
    save(
        folder / "receipt.json",
        dict(
            files=hashes,
            counts=counts,
            reference=files,
            classes=digest(o / f"classes{j}/receipt.json"),
        ),
    )


def freeze(o, blocks=DEVELOPMENT, *, preview=False, small=False, shifted=False, balanced=False):
    shifted = shifted or balanced
    variant = stratified if balanced else exposure if shifted else single
    small = small or shifted
    prefix = "balanced" if balanced else "exposure" if shifted else "single" if small else "history"
    fields = (*KEYS, "native", "label") if small else (*KEYS, "label")
    budget = 1200 if small else 2400
    classes = 824 if shifted else budget * 2 // 3
    if not preview and blocks != DEVELOPMENT:
        raise ValueError("incomplete development")
    panels = {t: [] for t in TASKS}
    files = {}
    quality = True
    reference = None
    for j in range(blocks):
        folder = o / f"{prefix}-grid{j}"
        receipt = folder / "receipt.json"
        files[str(receipt.relative_to(o))] = digest(receipt)
        info = json.loads(receipt.read_bytes())
        if reference is None:
            reference = info["reference"]
        if info["reference"] != reference or info["classes"] != digest(
            o / f"classes{j}/receipt.json"
        ):
            raise ValueError("changed historical inputs")
        c = info["counts"]
        if c["attempts"] != budget or c["scored"] != budget or c["clf"] != classes:
            raise ValueError("changed volume")
        quality = quality and c["clf_pass"] >= 0.9 * classes and c["weak"] <= 0.03 * classes
        for seed in partition(j)[1]:
            for task in TASKS:
                path = folder / f"{seed}-{task}.csv"
                if digest(path) != info["files"][path.name]:
                    raise ValueError("changed grid")
                scores = {}
                with path.open() as stream:
                    for r in csv.DictReader(stream):
                        key = tuple(int(r[k]) for k in fields)
                        x = np.array([float(r["primary"]), float(r["lower"])])
                        if (
                            key in scores
                            or key[:-1] not in (variant.GRID if small else SHAPES)
                            or key[-1]
                            not in (
                                range(len(SETTINGS) * (1 + TASKS.index(task)))
                                if small
                                else range(-1, len(SETTINGS))
                            )
                            or not np.isfinite(x).all()
                        ):
                            raise ValueError("invalid history score")
                        scores[key] = float(x.min())
                panels[task].append(scores)
    choice = pick(*(panels[t] for t in TASKS))
    choice.update(quality=quality, files=files, reference=reference, settings=SETTINGS)
    if not preview:
        dest = o / f"{prefix}-lock.json"
        if not dest.exists():
            save(dest, choice)
        if json.loads(dest.read_bytes()) != json.loads(json.dumps(choice)):
            raise ValueError("changed history choice")
    return choice


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("numeric", type=Path)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--block", type=int, choices=range(DEVELOPMENT))
    mode.add_argument("--preview", type=int, choices=range(1, DEVELOPMENT + 1))
    variant = p.add_mutually_exclusive_group()
    variant.add_argument("--single", action="store_true")
    variant.add_argument("--exposure", action="store_true")
    variant.add_argument("--balanced", action="store_true")
    args = p.parse_args()
    if args.block is not None:
        screen(
            args.out,
            args.numeric,
            args.block,
            small=args.single,
            shifted=args.exposure,
            balanced=args.balanced,
        )
    else:
        result = freeze(
            args.out,
            args.preview or DEVELOPMENT,
            preview=args.preview is not None,
            small=args.single,
            shifted=args.exposure,
            balanced=args.balanced,
        )
        print({k: v for k, v in result.items() if k not in ("files", "reference", "settings")})
