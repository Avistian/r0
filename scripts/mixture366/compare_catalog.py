"""Cross all original families into a frozen graph-core incumbent on a fresh panel."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from behavior import compare
from catalog import validate
from confirm import digest
from leaderboard import challenger, ranking
from portfolio import SIZES, ledger
from report import LIMITS, TASKS, gates, groups, summary, support
from screen import schedule
from sensitivity import resample

CORE = "graph-augmented"


def scheduled(root, name, plan, offset=7200):
    rows = ledger(root / f"{name}.jsonl")
    for r, (i, f, k) in zip(rows, schedule(plan, offset), strict=True):
        if (r["index"], r["address"], r["family"], r["setting"]) != (i, i, f, k) or r[
            "accepted"
        ] != r["delivered"]:
            raise ValueError(f"{name} schedule mismatch")
    return sorted(rows, key=lambda r: r["address"])


def replace(base, draws, plan, count):
    # Every substitution replaces one non-core request in each of 12 shape/task strata.
    # Refusals remain at their assigned positions. No outcome-dependent replacements.
    replacements = {(r["family"], r["address"] % 12): r for r in draws}
    result = list(base)
    for slot in range(12):
        ids = [i for i in range(slot, len(base), 12) if base[i]["family"] != CORE]
        if len(ids) != 48:
            raise ValueError("unexpected incumbent core")
        positions = np.random.default_rng([plan["slot_seed"], slot]).permutation(ids)
        for family, i in zip(plan["ranked"][:count], positions[:count], strict=True):
            r = replacements[family, slot]
            if (r["width"], r["task"]) != (base[i]["width"], base[i]["task"]):
                raise ValueError("shape mismatch")
            result[i] = r
    if sum(r["family"] == CORE for r in result) != 624:
        raise ValueError("core allocation changed")
    return result


def compare_catalog(root, incumbent, real_path, out):
    plan = json.loads((root / "portfolio.json").read_bytes())
    draws = ledger(root / "fresh48.jsonl")
    validate(draws, 36640)
    if (
        digest(incumbent) != plan["incumbent_sha256"]
        or plan["percentages"] != list(SIZES)
        or plan["discovery_sha256"] != digest(root / "discovery48.jsonl")
        or len(set(plan["ranked"])) != 48
        or set(plan["ranked"]) != {r["family"] for r in draws}
    ):
        raise ValueError("invalid portfolio")
    base = scheduled(root, "incumbent", incumbent)
    anchor = scheduled(root, "anchor", "anchor")
    panel = dict(baseline=scheduled(root, "baseline", "baseline"), incumbent=base)
    for count in SIZES:
        panel[f"plus{count}"] = replace(base, draws, plan, count)
    recipes = {
        f"plus{count}": dict(
            incumbent=plan["incumbent_sha256"],
            families=plan["ranked"][:count],
            replacement_pct=count,
            slot_seed=plan["slot_seed"],
            seed=plan["seed"],
            offset=plan["offset"],
        )
        for count in SIZES
    }
    report_panel(
        root, incumbent, real_path, out, panel, anchor, recipes, ["fresh48.jsonl", "portfolio.json"]
    )
    groups({"fresh": draws}, out / "families.csv", ["family"])


def report_panel(root, incumbent, real_path, out, panel, anchor, recipes, files):
    real = json.loads(real_path.read_bytes())
    before = support(panel, anchor, real, False)
    after = support(panel, anchor, real, True)
    out.mkdir(parents=True)
    (out / "incumbent.json").write_bytes(incumbent.read_bytes())
    hashes = {"plans/incumbent.json": digest(incumbent)}
    entries = []
    results = {}
    for name, rows in panel.items():
        stats = summary(rows)
        results[name] = dict(
            counts=stats,
            before=before[name],
            after=after[name],
            checks=gates(stats, after[name]),
            outcomes=Counter(r.get("reason", r.get("error", "").split(":")[0]) for r in rows),
            hard_reg=sum(
                r["scores"]["gbdt"] < 0.15
                for r in rows
                if r["task"] == "regression" and "scores" in r
            ),
            accepted_core=sum(r["accepted"] and r["family"] == CORE for r in rows),
        )
        if name == "baseline":
            continue
        if name != "incumbent":
            recipe = recipes[name]
            path = out / f"{name}.json"
            path.write_text(json.dumps(recipe, indent=1) + "\n")
            hashes[f"plans/{name}.json"] = digest(path)
        entries.append(challenger(out, dict(profiles=results, sha256=hashes), name))
    entries.sort(key=ranking, reverse=True)
    best = entries[0]["name"].split("/")[-1]
    (out / "best.json").write_bytes((out / f"{best}.json").read_bytes())
    # Diagnostic only. Do not select by probe behavior or real feature hits.
    scored = {name: [r for r in rows if "scores" in r] for name, rows in panel.items()}
    scored["narrow/anchor"] = anchor
    behavior = {task: compare(scored, task) for task in TASKS}
    for path in (
        "incumbent.jsonl",
        "anchor.jsonl",
        "baseline.jsonl",
        *files,
    ):
        hashes[path] = digest(root / path)
    board = dict(
        leader=best,
        status="FALLBACK",
        eligibility="HOLD",
        limits=LIMITS,
        ranking=entries,
        hashes=hashes,
    )
    for name, data in (("standings", board), ("behavior", behavior), ("profiles", results)):
        (out / f"{name}.json").write_text(json.dumps(data, indent=1, allow_nan=False) + "\n")
    (out / "sensitivity.json").write_text(
        json.dumps(resample(panel, anchor, real), indent=1) + "\n"
    )
    groups(panel, out / "shapes.csv", ["task", "width"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "incumbent", "real", "out"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    compare_catalog(args.root, args.incumbent, args.real, args.out)
