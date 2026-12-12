"""Apply the predeclared regression comparison and report the separate width checks."""

import argparse
import json
from pathlib import Path

import numpy as np
from allocation_audit import PAIRS
from confirm import digest
from robust_report import save


def gates(counts, reports, *, budget=2400, shifted=False):
    if budget not in (1200, 2400):
        raise ValueError("unexpected proposal budget")
    if shifted and budget != 1200:
        raise ValueError("invalid exposure budget")
    classes = 824 if shifted else budget * 2 // 3
    for c in counts:
        if c["scored"] != budget or c["clf"] != classes or c["delivered"] != 1008:
            raise ValueError("unexpected population")
    result = {}
    for task in ("classification", "regression"):
        result[task] = dict(
            primary=min(p["after"][task]["coverage"] for p in reports),
            lower=min(p["sensitivity"][task]["q10"] for p in reports),
            behavior=float(np.mean([p["sensitivity"][task]["behavior"] for p in reports])),
        )
    result.update(
        et=min(c["clf_pass"] / classes for c in counts),
        weak=max(c["weak"] / classes for c in counts),
    )
    result["pass"] = (
        result["et"] >= 0.90
        and result["weak"] <= 0.03
        and all(
            min(result[t]["primary"], result[t]["lower"]) >= limit
            for t, limit in zip(("classification", "regression"), (0.85, 0.80), strict=True)
        )
    )
    return result


def compare(stats, results):
    ref = results["breadth"]["regression"]["behavior"]
    for name, r in results.items():
        ratios = [g[name]["pairs"] / g["breadth"]["pairs"] for g in stats]
        r.update(
            worst_pair_ratio=max(ratios),
            gain=r["regression"]["behavior"] - ref,
            min_hard=min(g[name]["hard"] for g in stats),
            useful_delta=sum(g[name]["useful"] - g["breadth"]["useful"] for g in stats)
            / len(stats),
        )
        r["eligible"] = (
            r["pass"]
            and r["min_hard"] > 0
            and r["gain"] >= 0
            and r["useful_delta"] >= 0
            and max(ratios) < 1
        )
    return min(
        (k for k, v in results.items() if v["eligible"]),
        key=lambda k: (results[k]["worst_pair_ratio"], -results[k]["gain"]),
        default="breadth" if results["breadth"]["pass"] else "HOLD",
    )


def summarize(root):
    files = {}

    def read(path):
        files[str(path.relative_to(root))] = digest(path)
        return json.loads(path.read_bytes())

    summary = {}
    reference = []
    for width in (False, True):
        base = root / "width" if width else root
        stats = [
            read(base / str(pair[0]) / ("audit.json" if width else "stats.json")) for pair in PAIRS
        ]
        results = {}
        reports = [read(base / str(pair[0]) / f"{seed}.json") for pair in PAIRS for seed in pair]
        for name in stats[0]:
            results[name] = gates([s[name]["counts"] for s in stats], [p[name] for p in reports])
        if not width:
            summary["regression_choice"] = compare(stats, results)
        else:
            for i, p in enumerate(reports):
                if p["breadth"]["after"] != reference[i]["breadth"]["after"]:
                    raise ValueError("reference mismatch")
        if not width:
            reference = reports
        external = [
            read(base / str(pair[0]) / f"{seed}-open.json") for pair in PAIRS for seed in pair
        ]
        for name in results:
            results[name]["external"] = {
                k: round(sum(r[name][k] for r in external) / len(external), 6)
                for k in external[0][name]
            }
        summary["width" if width else "allocation"] = results
    budgets = [read(root / "width" / str(pair[0]) / "budget.json") for pair in PAIRS]
    summary["width_budgets"] = budgets
    for name in ("width-incumbent", "width-breadth"):
        summary["width"][name]["fixed_quota_pass"] = summary["width"][name]["pass"] and all(
            b["slots"] == [954, 24, 30] for b in budgets
        )
    save(root / "decision.json", dict(**summary, files=files, status="PRODUCTION_HOLD"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    summarize(p.parse_args().root)
