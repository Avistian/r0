"""Audit whether the frozen quotas still fit after reserving four entire response regimes."""

import argparse
import json
from collections import Counter
from pathlib import Path

import concentrated
from confirm import digest
from core_share import role
from crossfit import training
from effective import RESERVED, partition, validate, write_csv
from exposure import quota
from paired_breadth import decisions
from paired_report import csv_rows
from paired_shapes import locked, revised
from reduced_confirm import verify_fit
from report import TASKS
from robust_report import metrics, save

ROOT = (
    Path(__file__).resolve().parents[2] / "docs/verification/issue366/search/strata/paired-results"
)


def separate(parts):
    validate([r for part in parts for r in part])
    held = [r for part in parts for r in part if partition(r) == "reserved"]
    if {(r["family"], r["task"], r["width"]) for r in held} != set(RESERVED):
        raise ValueError("missing reserved cell")
    return [[r for r in part if partition(r) == "fit"] for part in parts], held


def check_block(o, w, j, choice, hashes, out, seen, replacements):
    offsets, panels, *parts = concentrated.inventory(o, w, j)
    path = o / f"paired{j}/primary-delivery.csv"
    if digest(path) != hashes[j]:
        raise ValueError("changed delivery ledger")
    rows = decisions([r for part in parts for r in part], csv_rows(path))
    for field in seen:
        ids = {r[field] for r in rows}
        if ids.intersection(seen[field]):
            raise ValueError("reused proposal across blocks")
        seen[field].update(ids)
    fit, held = separate(parts)
    ref, files, extra = training(o, w, j, parts)
    verify_fit(choice, j, extra)
    if files != choice["reference"]:
        raise ValueError("changed ranking history")
    policy = choice["primary"]
    original = revised(parts, ref, policy)["primary"]
    before = {r["identity"] for r in rows if r["delivered"]}
    if {r["identity"] for r in original} != before or len(before) != 1008:
        raise ValueError("original delivery drift")
    if replacements is not None:
        from transfer_reserve import substitute

        fit = substitute(parts, replacements)
        rows.extend(dict(r, delivered=False) for r in replacements)
    chosen = revised(fit, ref, policy).get("primary", [])
    selected = {r["identity"] for r in chosen}
    target = {
        (task, k): n
        for task, counts in zip(TASKS, quota(policy[4]), strict=True)
        for k, n in enumerate(counts)
        if n
    }
    if chosen and (
        Counter((r["task"], role(r)) for r in chosen) != target
        or len(selected) != 1008
        or any(partition(r) != "fit" or not r["accepted"] for r in chosen)
    ):
        raise ValueError("invalid fit inventory")
    tail = sum(
        r["accepted"] and r["task"] == "regression" and r["operation"] == "tail" for r in fit[2]
    )
    counts = Counter(r["family"] for r in held if r["accepted"])
    available = sum(
        r["accepted"] and r["task"] == "regression" and role(r) == 2 for part in fit for r in part
    )
    detail = [
        dict(
            address=r["address"],
            identity=r["identity"],
            source=r["sha256"],
            family=r["family"],
            task=r["task"],
            width=r["width"],
            accepted=int(r["accepted"]),
            original=int(r["delivered"]),
            role=partition(r),
            selected=int(r["identity"] in selected),
        )
        for r in rows
    ]
    write_csv(out / f"block{j}.csv", detail)
    result = dict(
        block=j,
        reserved=len(held),
        accepted=sum(counts.values()),
        **{f: counts[f] for f, _, _ in RESERVED},
        original_reserved=sum(r["identity"] in before for r in held),
        reg_tail=tail,
        reg_other=available,
        reg_required=target["regression", 2],
        fit=len(selected),
        replaced=len(before - selected) if chosen else None,
    )
    tests = []
    if chosen:
        for seed, (a, b) in zip(offsets, panels, strict=True):
            scores = metrics(dict(native=b, original=original, fit=chosen), a)
            saved = json.loads((o / f"paired{j}/{seed}.json").read_bytes())["primary"]
            for key in ("after", "sensitivity"):
                if saved[key] != scores["original"][key]:
                    raise ValueError("original reference drift")
            for name in ("original", "fit"):
                s = scores[name]
                tests.append(
                    dict(
                        block=j,
                        seed=seed,
                        profile=name,
                        clf=s["after"][TASKS[0]]["coverage"],
                        reg=s["after"][TASKS[1]]["coverage"],
                        clf_q10=s["sensitivity"][TASKS[0]]["q10"],
                        reg_q10=s["sensitivity"][TASKS[1]]["q10"],
                    )
                )
    return result, tests


def run(o, w, out, reserve=None):
    choice = locked(o)
    hashes = {
        int(r["block"]): r["delivery_sha256"]
        for r in csv_rows(ROOT / "scaling/replay-split-all.csv")
    }
    out.mkdir()
    rows = []
    tests = []
    seen = {k: set() for k in ("address", "identity", "sha256")}
    replacements = {}
    if reserve:
        from transfer_reserve import verify

        replacements = verify(o, w, reserve, choice)
    for j in range(48, 64):
        result, panels = check_block(o, w, j, choice, hashes, out, seen, replacements.get(str(j)))
        rows.append(result)
        tests.extend(panels)
        print(j, result["fit"], flush=True)
    write_csv(out / "availability.csv", rows)
    if tests:
        write_csv(out / "panels.csv", tests)
    save(
        out / "manifest.json",
        dict(
            reserved=RESERVED,
            recipe=digest(ROOT / "recipe.json"),
            files={p.name: digest(p) for p in sorted(out.glob("*.csv"))},
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "numeric", "out"):
        p.add_argument(key, type=Path)
    p.add_argument("--reserve", type=Path)
    args = p.parse_args()
    run(args.root, args.numeric, args.out, args.reserve)
