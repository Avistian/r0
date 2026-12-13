"""Audit the nine numeric/width policies on disjoint inventory pairs."""

import argparse
import json
import warnings
from pathlib import Path

from allocation_audit import statistics
from balance_decision import evaluate, winner
from breadth_audit import build, evidence, external, inputs, load_test
from breadth_confirm import generate
from confirm import digest
from core_audit import fill
from core_share import matrix, order, role
from effective import validate
from robust_control import SOURCE
from robust_report import metrics, save

FREEZE = SOURCE.parent / "numeric/frozen.json"
PAIRS = ((37110, 37120), (37130, 37140))
OFFSETS = {37110 + i * 10: 113808 + i * 3600 for i in range(4)}


def packet(out):
    frozen = json.loads(FREEZE.read_bytes())
    if (
        digest(out / "frozen.json") != digest(FREEZE)
        or {int(k): v for k, v in frozen["confirmation"].items()} != OFFSETS
        or frozen["weights"] != json.loads((out / "screen/weights.json").read_bytes())
    ):
        raise ValueError("unmatched shortlist")
    return frozen


def choose(rows, plan, weights):
    numeric, middle, wide = weights
    k, mode, n, c = plan["classification"]
    if mode or min(weights) <= 0:
        raise ValueError("expected global ranking with positive weights")
    accepted = sorted(
        [r for r in rows if r["task"] == "classification" and r["accepted"]],
        key=lambda r: r["address"],
    )
    ordered = order(matrix(accepted, False), "relative", neighbors=k)
    queue = []
    for rank, i in enumerate(ordered, 1):
        row = accepted[i]
        f = row["features"]
        score = float(rank)
        if f["categorical"] == 0:
            score /= numeric
        if 16 < f["width"] <= 32:
            score /= middle
        if f["width"] > 32:
            score /= wide
        queue.append((score, row["address"], row))
    remaining = [n, c, 672 - n - c]
    result = []
    for _, _, row in sorted(queue):
        group = role(row)
        if remaining[group] > 0:
            remaining[group] -= 1
            result.append(row)
    if any(remaining):
        raise ValueError("short classification pool")
    return sorted(result, key=lambda r: r["address"])


def select(rows, frozen):
    plan = frozen["core"]
    reg = fill(rows, "regression", plan["regression"], [])
    choices = {"mix-breadth": build(rows, frozen["plans"]["breadth"])[0]}
    for j, w in enumerate([[1, 1, 1], *frozen["weights"]]):
        clf = choose(rows, plan, w)
        if not j and clf != sorted(
            fill(rows, "classification", plan["classification"], []), key=lambda r: r["address"]
        ):
            raise ValueError("changed Margin control")
        choices[f"mix-{j}"] = sorted(clf + reg, key=lambda r: r["address"])
    return choices


def audit(args):
    frozen = packet(args.out)
    local = inputs(args)
    pair = (args.pair, args.pair + 10)
    panels, raw = load_test(args.out, pair, frozen["plans"], offsets=OFFSETS)
    rows = raw["breadth"]
    choices = select(rows, frozen)
    folder = args.out / f"audit-{pair[0]}"
    folder.mkdir()
    stats = {}
    for name, chosen in choices.items():
        ids = {r["identity"] for r in chosen}
        records = [dict(r, delivered=r["identity"] in ids) for r in rows]
        validate(records)
        shares = [sum(role(r) == j for r in chosen) for j in range(3)]
        if len(ids) != 1008 or (name != "mix-breadth" and shares != [504, 96, 408]):
            raise ValueError("wrong delivery")
        stats[name] = dict(
            **statistics(chosen),
            shares=shares,
            counts=evidence(folder, name, records, chosen)["counts"],
        )
    save(folder / "stats.json", stats)
    for seed, (a, b) in zip(pair, panels, strict=True):
        report = metrics(dict(native=b, **choices), a)
        save(folder / f"{seed}.json", report)
        save(folder / f"{seed}-open.json", external(choices, a, b, *local))


def decision(out):
    packet(out)
    stats = []
    reports = []
    opened = []
    for pair in PAIRS:
        folder = out / f"audit-{pair[0]}"
        stats.append(json.loads((folder / "stats.json").read_bytes()))
        for seed in pair:
            reports.append(json.loads((folder / f"{seed}.json").read_bytes()))
            opened.append(json.loads((folder / f"{seed}-open.json").read_bytes()))
    results = {
        name: evaluate(
            [s[name]["counts"] for s in stats],
            [r[name] for r in reports],
            [s[name]["shares"] for s in stats],
        )
        for name in stats[0]
    }
    selection = winner(results, "mix")
    for name, result in results.items():
        result["external"] = {
            field: round(sum(r[name][field] for r in opened) / 4, 6) for field in opened[0][name]
        }
    save(
        out / "decision.json",
        dict(selection=selection, results=results, production="HOLD", frozen=digest(FREEZE)),
    )


if __name__ == "__main__":
    warnings.filterwarnings("ignore", message="X does not have valid feature names")
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("out", "cache", "openml"):
        p.add_argument(key, type=Path)
    p.add_argument("paths", type=Path, nargs=3)
    p.add_argument("--pair", type=int, choices=(37110, 37130))
    p.add_argument("--generate", action="store_true")
    args = p.parse_args()
    if args.pair:
        if args.generate:
            packet(args.out)
            for seed in (args.pair, args.pair + 10):
                generate(args.out, seed, offsets=OFFSETS)
        audit(args)
    else:
        decision(args.out)
