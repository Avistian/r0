"""Confirm the fixed quotas and their adaptive width variants on disjoint banks."""

import argparse
import json
import os
import warnings
from pathlib import Path

from allocation_audit import statistics
from balance_verify import choose
from breadth_audit import build, evidence, external, inputs, load_test
from confirm import digest
from core_share import role
from effective import validate
from portfolio import ledger
from robust_control import SOURCE
from robust_report import metrics, save
from upstream import install
from width_audit import budget, extend
from width_draw import check, draw

FREEZE = SOURCE.parent / "balance/frozen.json"
PAIRS = ((37010, 37020), (37030, 37040))
START = 102768
OFFSETS = {37010 + i * 10: 99408 + i * 3600 for i in range(4)}
NAMES = ("margin", "behavior", "native", "breadth")


def packet(out):
    frozen = json.loads(FREEZE.read_bytes())
    if (
        frozen["core"] != json.loads((out / "plans.json").read_bytes())
        or list(range(*frozen["auxiliary"])) != list(range(START, START + 240))
        or {int(k): v for k, v in frozen["confirmation"].items()} != OFFSETS
        or digest(out / "validation/frozen.json") != digest(FREEZE)
    ):
        raise ValueError("changed confirmation")
    return frozen


def inventories(folder, raw, aux, frozen, idx):
    new, selected = extend(raw, aux, frozen["removed_block_seeds"][idx], adaptive=True)
    fixed = [r for r in selected if r["address"] < START + 240]
    if len(fixed) != sum(budget(aux, True)[1:]):
        raise ValueError("wrong width reservation")
    stats = {}
    inv = {}
    for tag, base, extra, slots in [("regular", raw, [], []), ("width", new[:-120], aux, fixed)]:
        for name in NAMES:
            key = tag + "-" + name
            if name == "breadth":
                chosen = selected if tag == "width" else build(raw, frozen["plans"]["breadth"])[0]
            else:
                plan = frozen["core"][name]
                chosen = choose(base, plan, slots)
                if [sum(role(r) == i for r in chosen) for i in range(3)] != [
                    plan[k] for k in ("native", "augmented", "other")
                ]:
                    raise ValueError("changed quota")
            ids = {r["address"] for r in chosen}
            records = [dict(r, delivered=r["address"] in ids) for r in base + extra]
            validate(records)
            if len(ids) != 1008 or len(records) != 2400:
                raise ValueError("changed inventory")
            inv[key] = chosen
            stats[key] = dict(
                **statistics(chosen), counts=evidence(folder, key, records, chosen)["counts"]
            )
    save(folder / "stats.json", stats)
    return inv


def audit(args):
    root = args.out / "validation"
    frozen = packet(args.out)
    local = inputs(args)
    wide = list(ledger(root / "aux/probe.jsonl"))
    if [r["address"] for r in wide] != list(range(*frozen["auxiliary"])):
        raise ValueError("changed width schedule")
    for r in wide:
        r["operation"] = (
            "native" if r["family"] == "graph-augmented" and r["task"] == "regression" else "curved"
        )
    for idx, pair in enumerate(PAIRS):
        panels, raw = load_test(root, pair, frozen["plans"], offsets=OFFSETS)
        folder = args.out / str(pair[0])
        folder.mkdir()
        inv = inventories(folder, raw["breadth"], wide[idx * 120 : (idx + 1) * 120], frozen, idx)
        for seed, (a, b) in zip(pair, panels, strict=True):
            save(folder / f"{seed}.json", metrics(dict(native=b, **inv), a))
            save(folder / f"{seed}-open.json", external(inv, a, b, *local))


if __name__ == "__main__":
    warnings.filterwarnings("ignore", message="X does not have valid feature names")
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("out", "cache", "openml"):
        p.add_argument(key, type=Path)
    p.add_argument("paths", type=Path, nargs=3)
    p.add_argument("--source", type=Path)
    args = p.parse_args()
    root = args.out / "validation"
    if args.source:
        if os.environ.get("PYTHONHASHSEED") != "0":
            raise ValueError("set PYTHONHASHSEED=0")
        install(args.source.resolve())
        root.mkdir()
        (root / "frozen.json").write_bytes(FREEZE.read_bytes())
        packet(args.out)
        (root / "native").mkdir()
        (root / "aux/native").mkdir(parents=True)
        draw(root / "aux", root, START, OFFSETS)
    check(root / "aux", START)
    audit(args)
