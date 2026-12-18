"""Paired effects on one separate synthetic graph panel. Keep all seed outputs separate."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
from compare_reference import digest
from context_study import SEEDS, TASKS, read
from encoding_study import save
from mixture367 import mixture_schedule as schedules
from mixture367.mixture_validation import relative_skill
from score_graphs import checkpoint, description, population

FIELDS = ("typed", "shuffled", "codes")


def estimate(rows, values, *, categorical=False):
    """Resample whole graphs within the 48 cells and preserve each seed and model pair."""
    if (
        values.ndim != 2
        or values.shape[0] not in (1, 2)
        or values.shape[1] != len(rows)
        or not np.isfinite(values).all()
    ):
        raise ValueError("invalid or unpaired scores")
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        groups[row["task"], row["width"], row["quarters"]].append(i)
    expected = {(t, w, q) for t in TASKS for w in (8, 16, 32, 64) for q in range(4)}
    if set(groups) != expected or any(
        sorted(rows[i]["window"] for i in idx) != list(range(4)) for idx in groups.values()
    ):
        raise ValueError("missing or repeated design cells")
    rng = np.random.default_rng(36768)
    idx = []
    draws = np.zeros(10000)
    paired = values.mean(0)
    tasks = defaultdict(list)
    for (task, _width, q), ids in sorted(groups.items()):
        sample = rng.choice(ids, (len(draws), len(ids)))
        if categorical and not q:
            continue
        idx.extend(ids)
        tasks[task].extend(ids)
        draws += paired[sample].sum(axis=1)
    return dict(
        tables=len(idx),
        per_seed=values[:, idx].mean(1).tolist(),
        mean=float(paired[idx].mean()),
        interval=np.quantile(draws / len(idx), [0.025, 0.975]).tolist(),
        task={k: float(paired[ids].mean()) for k, ids in tasks.items()},
    )


def checked(result, expected, label, tasks, receipt):
    rows = result["rows"]
    fixed = [description(*t) for t in tasks]
    if (
        result["split"] != "synthetic development"
        or not result["diagnostic_only"]
        or result["receipt_sha256"] != receipt
        or result["predictor"] != label
        or result["fingerprint"] != expected
        or result["panel_sha256"] != schedules.digest(fixed)
        or len(rows) != len(fixed)
    ):
        raise ValueError("wrong graph panel or weights")
    for row, item in zip(rows, fixed, strict=True):
        if (
            any(row[k] != v for k, v in item.items())
            or bool(item["quarters"]) != bool(row["category_columns"])
            or (not item["quarters"] and len({row[k] for k in FIELDS}) != 1)
        ):
            raise ValueError("different graph or numeric control predictions")
    return {
        k: np.asarray([relative_skill(row[k], row["constant"]) for row in rows]) for k in FIELDS
    }


def matched(root, labels):
    if not labels or len(set(labels)) != len(labels):
        raise ValueError("need distinct graph predictors")
    tasks = population(root)
    receipt = digest(root / "graph-held.json")
    anchor = None
    by_model = {}
    files = {}
    for family in labels:
        runs = [family] if family == "released" else [f"{family}-{letter}" for letter in SEEDS]
        scores = []
        for label in runs:
            expected, _ = checkpoint(root, label)
            path = root / f"held-{label}.json"
            result = read(path)
            arrays = checked(result, expected, label, tasks, receipt)
            if anchor is None:
                anchor = result["rows"]
            if any(
                any(r[k] != a[k] for k in ("category_columns", "max_support_levels", "constant"))
                for a, r in zip(anchor, result["rows"], strict=True)
            ):
                raise ValueError("different labels, features or constant predictions")
            scores.append(arrays)
            files[label] = digest(path)
        by_model[family] = {k: np.stack([r[k] for r in scores]) for k in FIELDS}
    return tasks, receipt, files, anchor, by_model


def compare(root, labels):
    _, receipt, files, anchor, by_model = matched(root, labels)
    summary = {}
    contrasts = {}
    for family, rep in by_model.items():
        typed = rep["typed"]
        summary[family] = dict(
            overall=estimate(anchor, typed),
            categorical=estimate(anchor, typed, categorical=True),
            shuffle_drop=estimate(anchor, typed - rep["shuffled"], categorical=True),
            typed_minus_codes=estimate(anchor, typed - rep["codes"], categorical=True),
        )
        if family.endswith("-typed"):
            for name in ("10000", "codes"):
                other = family.removesuffix("typed") + name
                if other not in by_model:
                    continue
                other_scores = by_model[other]
                diff = typed - other_scores["typed"]
                contrasts[f"{family}-minus-{name}"] = dict(
                    overall=estimate(anchor, diff),
                    categorical=estimate(anchor, diff, categorical=True),
                    shuffle_drop=estimate(
                        anchor,
                        diff - (rep["shuffled"] - other_scores["shuffled"]),
                        categorical=True,
                    ),
                    codes=estimate(anchor, rep["codes"] - other_scores["codes"], categorical=True),
                )
    return dict(
        split="synthetic development",
        diagnostic_only=True,
        receipt_sha256=receipt,
        reports=files,
        summary=summary,
        paired=contrasts,
        above_32=sum(r["max_support_levels"] > 32 for r in anchor),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument(
        "--families",
        nargs="+",
        required=True,
        choices=[
            "released",
            "paper-v2-10000",
            "paper-v2-typed",
            "cpu-v2-10000",
            "cpu-v2-typed",
            "cpu-v2-codes",
        ],
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    save(args.out, compare(args.root, args.families))
