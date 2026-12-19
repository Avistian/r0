"""Distinguish ordering from the default class decision on the 16 imbalanced datasets."""

import argparse
import csv
import hashlib
import math
import sys
from pathlib import Path
from statistics import mean

import numpy as np
from view_comparisons import DOC, read

RANK_SHA = "2002c815695589fbf8dba1f2fac922b8ad29c6d47c7e525ded264a1dff353780"
TRIALS = ("original", "fixed", "varied", "released")
FIELDS = ("recall", "specificity", "ap", "auc", "recall_at_k", "specificity_at_k")


def metrics(y, probability, k):
    """Use one score per query. Average over whole groups of equal scores."""
    n = len(y)
    if (
        y.dtype != np.bool_
        or y.shape != (n,)
        or probability.shape != (n,)
        or not 1 <= k <= n
        or not 0 < y.sum() < n
        or not np.isfinite(probability).all()
        or np.any((probability < 0) | (probability > 1))
    ):
        raise ValueError("invalid ranking inputs")
    order = np.argsort(-probability, kind="stable")
    s = probability[order]
    end = np.flatnonzero(np.r_[s[1:] != s[:-1], True]) + 1
    positive = np.cumsum(y[order])[end - 1]
    incoming = np.diff(np.r_[0, positive])
    count = np.diff(np.r_[0, end])
    p = positive[-1]
    q = n - p
    ap = (incoming @ (positive / end)) / p
    negatives_below = q - (end - positive)
    auc = (incoming @ (negatives_below + 0.5 * (count - incoming))) / (p * q)
    places = np.clip(k - (end - count), 0, count)
    chosen = (places / count) @ incoming
    return dict(
        ap=float(ap),
        auc=float(auc),
        recall_at_k=float(chosen / p),
        specificity_at_k=float(1 - (k - chosen) / q),
    )


def export(args):
    from context_outcomes import collect, extra, original
    from mixture367.evaluate_arena import PANEL
    from official_reference import no_network
    from paper_errors import auc

    from r0.modules import comparison

    sys.addaudithook(no_network)
    data = original(args.runs / "identity")
    for policy in ("fixed", "varied"):
        for letter in ("a", "b"):
            data[policy + "_" + letter] = extra(args, policy, letter)
    fields, diag = collect(args.tables, data)
    decisions = {
        (number, name): (rec, spec)
        for number, task, name, rec, spec, _, _ in diag
        if task == "binary"
    }
    rows = []
    for spec, info in zip(comparison.arena_panel(PANEL), fields, strict=True):
        if not info["minority"]:
            continue
        episode = comparison.arena_table(args.tables, spec).episode
        view, y = episode.predictor_view(), episode.query_targets
        index = min(range(2), key=lambda j: view.context_targets.count(view.classes[j]))
        label = view.classes[index]
        prior = view.context_targets.count(label) / view.context_count
        k = max(1, math.floor(len(y) * prior + 0.5))
        positive = np.asarray([v == label for v in y])
        i = info["number"]
        for name, (_, records) in data.items():
            raw = records[i - 1]
            score = np.asarray(raw["values"], dtype=float)[:, index]
            values = metrics(positive, score, k)
            if not math.isclose(auc(positive, score), values["auc"], abs_tol=1.0e-14, rel_tol=0.0):
                raise ValueError("pair count and rank statistics disagree")
            recall, specificity = decisions[i, name]
            rows.append(
                dict(
                    number=i,
                    predictor=name,
                    queries=len(y),
                    k=k,
                    recall=recall,
                    specificity=specificity,
                    **values,
                )
            )
    if len(rows) != 16 * len(data):
        raise ValueError("missing development datasets")
    with args.out.open("x", newline="") as out:
        writer = csv.DictWriter(
            out, fieldnames=rows[0].keys(), lineterminator="\n", extrasaction="raise"
        )
        writer.writeheader()
        writer.writerows(rows)
    print("verified", len(rows), hashlib.sha256(args.out.read_bytes()).hexdigest())
    for name in data:
        print(
            name,
            {
                key: round(mean(r[key] for r in rows if r["predictor"] == name), 6)
                for key in ("ap", "auc", "recall", "specificity", "recall_at_k", "specificity_at_k")
            },
        )


def paired(v):
    rng = np.random.default_rng(36709)
    means = v.mean(1)
    draws = rng.choice(means, (10000, len(means))).mean(1)
    return dict(
        mean=float(means.mean()),
        interval=np.quantile(draws, [0.025, 0.975]).tolist(),
        positive=int(np.sum(means > 0)),
        positive_each_seed=int(np.sum((v > 0).all(axis=1))),
    )


def analyze(path=DOC / "context-catalog/context-ranking.csv", pin=RANK_SHA):
    rows = read(path, pin)
    keys = {k: ([k] if k == "released" else [k + "_a", k + "_b"]) for k in TRIALS}
    terms = set(name for names in keys.values() for name in names)
    data = {}
    for row in rows:
        number = int(row["number"])
        name = row["predictor"]
        if not (1 <= number <= 48 and name in terms and 0 < int(row["k"]) <= int(row["queries"])):
            raise ValueError("invalid operating group")
        if name in data.setdefault(number, {}):
            raise ValueError("duplicate operating group")
        if any(not (0 <= float(row[k]) <= 1) for k in FIELDS):
            raise ValueError("invalid diagnostic value")
        data[number][name] = row
    if len(data) != 16:
        raise ValueError("need the original 16 imbalanced datasets")
    for record in data.values():
        sizes = {(r["queries"], r["k"]) for r in record.values()}
        if set(record) != terms or len(sizes) != 1:
            raise ValueError("different review capacity or missing predictor")
    if (
        sum(int(record["released"]["queries"]) for record in data.values()) != 15922
        or sum(int(record["released"]["k"]) for record in data.values()) != 1534
    ):
        raise ValueError("different population")
    values = {}
    for name, predictors in keys.items():
        values[name] = {
            k: np.asarray([[float(rec[p][k]) for p in predictors] for rec in data.values()])
            for k in FIELDS
        }
    results = {}
    for name, ms in values.items():
        results[name] = dict(metrics={k: float(v.mean()) for k, v in ms.items()})
        if name != "released":
            results[name]["released_minus_model"] = {
                k: paired(values["released"][k] - v) for k, v in ms.items()
            }
        if name == "varied":
            results[name]["varied_minus_fixed"] = {
                k: paired(v - values["fixed"][k]) for k, v in ms.items()
            }
    return results


def main():
    import json

    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action")
    private = sub.add_parser("export", help="Rebuild from the checked local predictions")
    for name in ("runs", "tables", "scores", "out"):
        private.add_argument("--" + name, type=Path, required=True)
    parsed = parser.parse_args()
    if parsed.action == "export":
        export(parsed)
    else:
        print(json.dumps(analyze(), sort_keys=True, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
