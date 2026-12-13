"""Describe the same 32 references across width trials without selecting on real datasets."""

import argparse
import json
from pathlib import Path
from statistics import mean

from confirm import digest
from effective import write_csv
from joint_validation import partition
from report import TASKS
from robust_report import save

TRIALS = {
    "shape": ("confirm", ""),
    "weight": ("weighted", "weight-"),
    "route": ("routed", "route-"),
    "strata": ("strata", "strata-"),
    "dense": ("dense", "dense-"),
    "history": ("history", "history-"),
    "single": ("single", "single-"),
    "exposure": ("exposure", "exposure-"),
    "balanced": ("balanced-confirm", "balanced-"),
    "concentrated": ("concentrated", "concentrated-"),
    "nine": ("reduced", "reduced-"),
}


def frontier(rows, fields):
    complete = [r for r in rows if r["panels"] == 32]
    return {
        r["name"]
        for r in complete
        if not any(
            all(q[k] >= r[k] for k in fields) and any(q[k] > r[k] for k in fields) for q in complete
        )
    }


def read(p):
    return json.loads(p.read_bytes())


def metrics(report, real, meta, key):
    result = {}
    for task, tag in zip(TASKS, ("clf", "reg"), strict=True):
        p = report[key]
        result[tag] = p["after"][task]["coverage"]
        result[tag + "_q10"] = p["sensitivity"][task]["q10"]
        result[tag + "_outside"] = p["after"][task]["outside_learnable"]
        result[tag + "_behavior"] = p["sensitivity"][task]["behavior"]
        result[tag + "_local"] = (
            sum(r["hits"]["baseline" if key == "native" else key] for r in real[task].values())
            / 100
        )
    for dataset in ("california", "house"):
        result[dataset] = real["regression"][dataset]["hits"][
            "baseline" if key == "native" else key
        ]
    return dict(result, **meta[key])


def compare(o, name, tag, key, controls):
    stats = []
    values = []
    passed = 0
    for j in range(32, 48):
        folder = o / f"{tag}{j}"
        if not (folder / "done").exists():
            raise ValueError("unfinished comparison")
        book = read(folder / "stats.json")
        if key != "native" and key not in book:
            continue
        if key != "native":
            stats.append(book[key])
        for seed in partition(j)[1]:
            report = read(folder / f"{seed}.json")
            real = read(folder / f"{seed}-real20.json")
            meta = read(folder / f"{seed}-refined.json")
            anchor = (
                meta["native"],
                meta["control"],
                [report["control"]["after"][t]["n"] for t in TASKS],
                [
                    r["hits"][k]
                    for t in TASKS
                    for _, r in sorted(real[t].items())
                    for k in ("baseline", "control")
                ],
            )
            if controls.setdefault(seed, anchor) != anchor:
                raise ValueError(f"unmatched control {seed} {name}")
            r = metrics(report, real, meta, key)
            passed += int(
                min(r["clf"], r["clf_q10"]) >= 0.85 and min(r["reg"], r["reg_q10"]) >= 0.8
            )
            values.append(r)
    result = dict(name=name, panels=len(values), coverage_passes=passed)
    if not values:
        return result
    for k in values[0]:
        reduce = min if k in ("clf", "reg", "clf_q10", "reg_q10") else mean
        result[k] = round(reduce(v[k] for v in values), 7)
    if stats:
        for field in ("attempts", "accepted", "delivered"):
            result[field] = mean(s["counts"][field] for s in stats)
        for k in (
            "et",
            "weak",
            "wide",
            "narrow",
            "masked",
            "hard",
            "useful",
            "pairs",
            "native_median_s",
        ):
            reduce = (
                min
                if k in ("et", "wide", "narrow", "masked")
                else max
                if k in ("weak", "native_median_s")
                else mean
            )
            result[k] = round(reduce(s[k] for s in stats), 7)
    return result


def run(o, out):
    controls = {}
    rows = [compare(o, k, t, "primary", controls) for k, (t, _) in TRIALS.items()]
    rows.extend(compare(o, k, "confirm", k, controls) for k in ("breadth", "control", "native"))
    keys = sorted(
        {
            k
            for r in rows
            for k in r
            if k.startswith(("OpenML_", "BeyondArena_", "CC18_", "TabArena_"))
        }
    )
    if len(keys) != 7 or len(controls) != 32:
        raise ValueError("incomplete external groups")
    front = frontier(rows, keys)
    columns = list(dict.fromkeys(k for r in rows for k in r))
    out.mkdir()
    write_csv(
        out / "matched.csv",
        [dict({k: r.get(k) for k in columns}, metadata_frontier=r["name"] in front) for r in rows],
    )
    decisions = []
    for name, (_, prefix) in TRIALS.items():
        p = o / f"{prefix}decision-47.json"
        result = read(p)
        d = result["full"]
        decisions.append(
            dict(
                name=name,
                first_six=result["six_reference"]["decision"],
                full=d["decision"],
                planned=32 if name == "nine" else 48 if name == "concentrated" else 72,
                observed=len(d["panels"]),
                failed=" ".join(k for k, v in d.get("checks", {}).items() if not v),
                source=p.name,
                sha256=digest(p),
            )
        )
    write_csv(out / "decisions.csv", decisions)
    within = frontier([r for r in rows if r.get("attempts") == 1200], keys)
    save(
        out / "frontier.json", dict(fields=keys, profiles=sorted(front), within_1200=sorted(within))
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    run(args.root, args.out)
