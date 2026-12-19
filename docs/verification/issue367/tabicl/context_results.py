"""Evaluate the fixed and varied context schedules on the same anonymized development losses."""

import math
from collections import Counter
from statistics import mean

import numpy as np
from view_comparisons import DOC, LETTERS, TASKS, comparison, read, scores, summarize

ROOT = DOC / "context-catalog"
ERRORS_SHA = "e3490625f77ca1c9acc1783099cd4fed7c36f602fc19e801196c595779e557a7"
DIAG_SHA = "9c067dbeb81c328db8a8b6167e559605939daa71649d68d7392ff94f546902d8"
MODES = ("fixed", "varied")
LABELS = ("original", "fixed", "varied", "released")
CONTRASTS = (
    ("varied", "fixed", 1),
    ("fixed", "original", 2),
    ("varied", "original", 2),
)


def pairs(label):
    if label == "released":
        return ["released"]
    return [label + "_" + k for k in LETTERS]


def check_diagnostics(rows, diagnostics, labels=LABELS):
    expected = set()
    for i, r in enumerate(rows, 1):
        if r["minority"] not in ("0", "1") or (r["minority"] == "1" and r["task"] != "binary"):
            raise ValueError("invalid minority indicator")
        if r["minority"] == "1" or r["task"] == "regression":
            expected.update((str(i), r["task"], name) for label in labels for name in pairs(label))
    if len(expected) != 28 * sum(len(pairs(label)) for label in labels):
        raise ValueError("incomplete diagnostic inputs")
    values = {}
    for rec in diagnostics:
        key = rec["number"], rec["task"], rec["predictor"]
        if key not in expected:
            raise ValueError("unmatched or repeated diagnostic")
        expected.remove(key)
        for k in ("minority_recall", "specificity", "coverage90", "width90"):
            if (rec["task"] == "binary") != (k in ("minority_recall", "specificity")):
                if rec[k] != "":
                    raise ValueError("unexpected diagnostic")
                continue
            value = float(rec[k])
            if not math.isfinite(value) or value < 0 or (k != "width90" and value > 1):
                raise ValueError("invalid diagnostic value")
            values.setdefault((rec["predictor"], k), []).append(value)
    if expected:
        raise ValueError("missing diagnostic")
    report = {}
    for label in labels:
        report[label] = {}
        for field, size in (
            ("minority_recall", 16),
            ("specificity", 16),
            ("coverage90", 12),
            ("width90", 12),
        ):
            series = [values[p, field] for p in pairs(label)]
            if any(len(s) != size for s in series):
                raise ValueError("different diagnostic population")
            report[label][field] = mean(mean(s) for s in series)
    return report


def regression_change(diagnostics):
    """Compare coverage and width on each dataset after averaging the two seeds."""
    data = {(r["number"], r["predictor"]): r for r in diagnostics if r["task"] == "regression"}
    ids = sorted({i for i, _ in data})

    def values(label, key):
        return np.array([mean(float(data[i, p][key]) for p in pairs(label)) for i in ids])

    start = values("fixed", "coverage90")
    return dict(
        below_nominal_before=int((start < 0.9).sum()),
        coverage90_lower=int((values("varied", "coverage90") < start).sum()),
        width90_lower=int((values("varied", "width90") < values("fixed", "width90")).sum()),
    )


def analyze(folder, errors_sha, diagnostics_sha):
    path = folder / "context-errors.csv"
    tasks, values = scores(path, errors_sha, MODES)
    rows = read(path, errors_sha)
    diagnostics = read(folder / "context-diagnostics.csv", diagnostics_sha)
    if sum(int(r["queries"]) for r in rows) != 40837 or any(int(r["queries"]) <= 0 for r in rows):
        raise ValueError("unexpected query census")
    sizes = np.array([int(r["context"]) for r in rows])
    long = sizes == 3072
    if any(not 448 <= n <= 1536 and n != 3072 for n in sizes) or Counter(tasks[long]) != {
        "binary": 20,
        "multiclass": 2,
        "regression": 7,
    }:
        raise ValueError("different labeled contexts")
    checks = check_diagnostics(rows, diagnostics)
    baseline = float(summarize(tasks, values["released"]).mean())
    by_model = {}
    for label in LABELS:
        v = values[label]
        full = summarize(tasks, v)
        by_model[label] = dict(
            macro=float(full.mean()),
            by_task=full.mean(1).tolist(),
            by_seed=full.mean(0).tolist(),
            gap=float(full.mean() - baseline),
            quality=checks[label],
        )
    groups = {}
    for tag, mask in [("long", long), ("shorter", ~long)]:
        group = dict(sizes=[int((tasks[mask] == t).sum()) for t in TASKS])
        group["wins_both"] = int((values["varied"][mask] > values["fixed"][mask]).all(1).sum())
        for label in LABELS:
            v = summarize(tasks[mask], values[label][mask])
            weighted = (
                sum(
                    (
                        values[label][mask & (tasks == t)].mean(1).sum()
                        / np.count_nonzero(tasks == t)
                    )
                    for t in TASKS
                )
                / 3
            )
            group[label] = dict(
                macro=float(v.mean()),
                by_task=v.mean(1).tolist(),
                contribution_to_overall=float(weighted),
            )
        groups[tag] = group
    results = {}
    for a, b, n in CONTRASTS:
        key = a + "_minus_" + b
        delta = values[a] - values[b]
        stat = comparison(tasks, delta, n, np.random.default_rng(36709))
        stat["confidence"] = 1.0 - 0.05 / n
        stat["wins_each_seed"] = (delta > 0).sum(0).tolist()
        stat["wins_both"] = int((delta.min(1) > 0).sum())
        results[key] = stat
    return dict(
        models=by_model,
        comparisons=results,
        context=groups,
        regression=regression_change(diagnostics),
    )


def main():
    import json

    result = analyze(ROOT, ERRORS_SHA, DIAG_SHA)
    print(json.dumps(result, sort_keys=True, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
