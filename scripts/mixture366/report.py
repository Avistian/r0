"""Recompute the bounded CPU evidence from address ledgers. No learner promotion."""

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

import numpy as np
from scipy.spatial import cKDTree

PROFILES = ("control", "reference", "compact", "diverse")
TASKS = ("classification", "regression")
KEYS = ("width", "rank", "categorical", "unique", "missing", "tail", "skew", "corr")
LIMITS = dict(
    classification=0.85, regression=0.80, pass_rate=0.9, weak=0.03, median_s=0.75, tables=1000
)


def load(root, name):
    rows = list(map(json.loads, (root / f"{name}.jsonl").read_text().splitlines()))
    expected = range(0, 240, 3) if name == "i2" else range(1152 if name == "control" else 1200)
    for i, r in zip(expected, rows, strict=True):
        if (
            r["address"] != i
            or r["profile"] != name
            or r["task"] != TASKS[int(i % 3 == 0)]
            or r["delivered"] != r["accepted"]
            or ("scores" in r) == ("error" in r)
            or (r["accepted"] and r.get("reason") != "accepted")
        ):
            raise ValueError(f"inconsistent receipt at {name}/{i}")
    return rows


def cost(r):
    return r["seconds"] + r.get("postprocess_s", 0)


def avg(values):
    values = list(values)
    return round(float(np.mean(values)), 6) if values else None


def summary(rows):
    ok = [r for r in rows if "scores" in r]
    clf = [r for r in ok if r["task"] == TASKS[0]]
    accepted = [r for r in ok if r["accepted"]]
    seconds = sum(map(cost, rows))
    return dict(
        attempts=len(rows),
        scored=len(ok),
        failures=len(rows) - len(ok),
        accepted=len(accepted),
        delivered=sum(r["delivered"] for r in rows),
        clf=len(clf),
        clf_pass=sum(r["accepted"] for r in clf),
        weak=sum(r["scores"]["gbdt"] < 0.02 for r in clf),
        weak_accepted=sum(r["accepted"] and r["scores"]["gbdt"] < 0.02 for r in clf),
        ceiling_n=sum(r["ceiling"] is not None for r in clf),
        raw_ceiling=avg(r["raw_ceiling"] for r in clf if r["raw_ceiling"] is not None),
        ceiling=avg(r["ceiling"] for r in clf if r["ceiling"] is not None),
        gbdt=avg(r["scores"]["gbdt"] for r in ok),
        after=avg(r["scores"]["gbdt"] for r in accepted),
        rank=avg(r["features"]["rank"] for r in ok),
        missing=avg(r["features"]["missing"] for r in ok),
        worker_s=round(seconds, 4),
        accepted_s=round(sum(map(cost, accepted)), 4),
        delivered_per_worker_s=round(sum(r["delivered"] for r in rows) / seconds, 4),
        median_s=round(median(r["seconds"] for r in rows), 6),
        peak_kib=max(max(r["rss_kib"], r.get("audit_rss_kib", 0)) for r in rows),
    )


def groups(panel, path, by):
    records = []
    for profile, rows in panel.items():
        splits = defaultdict(list)
        for r in rows:
            splits[tuple(r[k] for k in by)].append(r)
        for key, part in sorted(splits.items()):
            records.append(
                dict(profile=profile, **dict(zip(by, key, strict=True)), **summary(part))
            )
    with path.open("w") as f:
        out = csv.DictWriter(f, fieldnames=list(records[0]), lineterminator="\n")
        out.writeheader()
        out.writerows(records)


def breadth(rows):
    structure, behavior = Counter(), Counter()
    curves = []
    examples = {}
    pair = []
    for i, r in enumerate(rows, 1):
        f = r["features"]
        cell = (
            r["family"],
            r["task"],
            r["width"],
            f["missing"] > 0,
            int(3 * f["categorical"]),
            int(4 * f["rank"]),
        )
        structure[cell] += 1
        key = (
            r["task"],
            r["width"],
            *(
                int(np.floor(np.clip(r["scores"][k], -1, 1) * 5))
                for k in ("gbdt", "trees", "linear", "nearest")
            ),
        )
        behavior[key] += 1
        if key in examples and examples[key]["family"] != r["family"] and not pair:
            pair = [examples[key]["address"], r["address"]]
        examples.setdefault(key, r)
        if i in (100, 250, 500, len(rows)):
            curves.append([i, len(structure), len(behavior)])

    def stats(c):
        p = np.array(list(c.values())) / len(rows)
        return dict(
            cells=len(p),
            entropy_effective=round(float(np.exp(-p @ np.log(p))), 2),
            collision_effective=round(float(1 / (p @ p)), 2),
            largest=round(float(max(p)), 5),
        )

    return dict(structure=stats(structure), behavior=stats(behavior), curve=curves, pair=pair)


def support(panel, anchor, real, accepted, *, seed=366):
    result = {name: {} for name in panel}
    for task in TASKS:

        def eligible(rows, task=task):
            return [
                r
                for r in rows
                if r["task"] == task and "scores" in r and (not accepted or r["accepted"])
            ]

        pools = {name: eligible(rows) for name, rows in panel.items()}
        target = eligible(anchor)
        size = min(map(len, [target, *pools.values()]))
        if size < 4:
            raise ValueError("insufficient common support")

        def sample(rows, size=size):
            return [rows[i] for i in np.random.default_rng(seed).permutation(len(rows))[:size]]

        def vector(features):
            return np.array([[f[k] for k in KEYS] for f in features])

        a = vector([r["features"] for r in sample(target)])
        scale = np.maximum(a.std(0), [1, 0.01, 0.01, 0.01, 0.01, 0.001, 0.01, 0.001])
        tree = cKDTree(a / scale)
        radius = tree.query(a / scale, k=4)[0][:, 3]
        for name, pool in pools.items():
            rows = sample(pool)
            b = vector([r["features"] for r in rows]) / scale
            candidate = cKDTree(b)
            dist, j = tree.query(b)
            outside = dist > radius[j]
            learnable = np.array([0.02 <= r["scores"]["gbdt"] <= 0.98 for r in rows])
            entry = dict(
                n=size,
                coverage=avg(candidate.query(a / scale)[0] <= radius),
                inside=avg(~outside),
                outside_learnable=avg(outside & learnable),
            )
            if task == TASKS[0] and real:
                x = vector(real.values()) / scale
                entry["cc18_hits"] = [
                    key
                    for key, hit in zip(
                        real,
                        candidate.query(x)[0] <= radius[tree.query(x)[1]],
                        strict=True,
                    )
                    if hit
                ]
            result[name][task] = entry
    return result


def gates(s, support):
    tests = dict(
        tables=s["scored"] >= LIMITS["tables"],
        pass_rate=s["clf"] > 0 and s["clf_pass"] >= s["clf"] * LIMITS["pass_rate"],
        weak=s["clf"] > 0 and s["weak"] <= s["clf"] * LIMITS["weak"],
        **{task: support[task]["coverage"] >= LIMITS[task] for task in TASKS},
    )
    return {k: "PASS" if v else "HOLD" for k, v in tests.items()}


def run(root, out):
    out.mkdir(parents=True)
    panel = {k: load(root, k) for k in PROFILES}
    anchor = load(root, "anchor")
    real = json.loads((root / "real.json").read_text())
    if len(real) != 9:
        raise ValueError("incomplete local real panel")
    before = support(panel, anchor, real, False)
    after = support(panel, anchor, real, True)
    result = {}
    cards = []
    for name, rows in panel.items():
        scored = [r for r in rows if "scores" in r]
        accepted = [r for r in scored if r["accepted"]]
        s = summary(rows)
        result[name] = dict(
            counts=s,
            before=before[name],
            after=after[name],
            checks=gates(s, after[name]),
            breadth_before=breadth(scored),
            breadth_after=breadth(accepted),
            outcomes=Counter(r.get("reason", r.get("error", "").split(":")[0]) for r in rows),
        )
        if name == "compact":
            cards.extend([accepted[0], next(r for r in scored if not r["accepted"])])
            cards.extend(rows[i] for i in result[name]["breadth_after"]["pair"])
        if name == "control":
            cards.append(next(r for r in rows if "GenerationResourceError" in r.get("error", "")))
    i2 = load(root, "i2")
    probe = [r for r in i2 if "scores" in r][:50]
    diag = dict(
        counts=summary(i2),
        probe=len(probe),
        hard=sum(r["scores"]["gbdt"] < 0.15 for r in probe),
        accepted_hard=sum(r["accepted"] and r["scores"]["gbdt"] < 0.15 for r in probe),
        speed="PASS" if median(r["seconds"] for r in i2) <= LIMITS["median_s"] else "HOLD",
    )
    record = dict(
        limits=LIMITS,
        profiles=result,
        i2=diag,
        anchor=summary(anchor),
        full_real="HOLD",
        learner_consumption="NOT_MEASURED",
        decision="HOLD",
    )
    for key, value in (("summary", record), ("cards", cards)):
        (out / f"{key}.json").write_text(json.dumps(value, allow_nan=False, indent=1) + "\n")
    groups(panel, out / "families.csv", ["family"])
    groups(panel, out / "shapes.csv", ["task", "width"])
    groups(panel, out / "cells.csv", ["family", "task", "width"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    run(args.root, args.out)
