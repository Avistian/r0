"""One fresh-seed repeat of the frozen fallback and its two predecessors."""

import argparse
import json
import multiprocessing as mp
import warnings
from collections import defaultdict
from pathlib import Path

import torch
from catalog import evaluate
from compare_catalog import scheduled
from confirm import digest
from portfolio import ledger
from produce import produce
from report import gates, summary, support
from shortlist import assemble

from r0.modules.generation import TrainingMixture

SEED = 36660


def recipes(folder):
    board = json.loads((folder / "standings.json").read_bytes())
    result = {}
    for name in ("plus6", board["leader"]):
        file = folder / f"{name}.json"
        if digest(file) != board["hashes"][f"plans/{name}.json"]:
            raise ValueError("recipe mismatch")
        recipe = json.loads(file.read_bytes())
        if recipe["incumbent"] != digest(folder / "incumbent.json") or recipe["slot_seed"] != 36641:
            raise ValueError("base mismatch")
        result[name] = recipe["weights"]
    return result


def requested(plans, seed=SEED):
    wanted = {(f, k) for plan in plans.values() for f, mode, w in plan for k in range(w)}
    src = TrainingMixture("control", seed=seed)
    ids = [i for i in range(1152) if (src.proposal(i).family, i // 576) in wanted]
    if len(ids) != len(wanted) * 12:
        raise ValueError("incomplete schedule")
    return ids


def generate(root, ids):
    torch.set_num_threads(1)
    control = root / "control"
    control.mkdir()
    with mp.get_context("fork").Pool(4) as pool:
        pool.map(produce, [("control", i, control, 60, SEED) for i in ids], chunksize=1)
        with (root / "repeat.jsonl").open("x") as stream:
            for r in pool.imap(evaluate, ((root, SEED, i, "argmax") for i in ids)):
                print(json.dumps(r, allow_nan=False), file=stream)


def compare(root, folder, plans, ids, real):
    groups = defaultdict(dict)
    for i, r in zip(ids, ledger(root / "repeat.jsonl"), strict=True):
        if r["address"] != i or r["seed"] != SEED:
            raise ValueError("repeat address mismatch")
        groups[r["family"], "argmax", i // 576 + 1][i % 12] = r
    base = scheduled(root, "incumbent", folder / "incumbent.json", 14400)
    anchor = scheduled(root, "anchor", "anchor", 14400)
    panel = dict(native=scheduled(root, "baseline", "baseline", 14400), incumbent=base)
    for name, plan in plans.items():
        panel[name] = assemble(base, groups, plan)
    hits = support(panel, anchor, json.loads(real.read_bytes()), True)
    result = {}
    for name, rows in panel.items():
        counts = summary(rows)
        result[name] = dict(counts=counts, after=hits[name], checks=gates(counts, hits[name]))
    return dict(
        seed=SEED,
        offset=14400,
        leader_sha256=digest(folder / "best.json"),
        ledgers={p.name: digest(p) for p in sorted(root.glob("*.jsonl"))},
        profiles=result,
    )


if __name__ == "__main__":
    warnings.filterwarnings("ignore", message="X does not have valid feature names")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--real", type=Path)
    args = parser.parse_args()
    plans = recipes(args.folder)
    ids = requested(plans)
    if args.real:
        print(json.dumps(compare(args.root, args.folder, plans, ids, args.real), indent=1))
    else:
        generate(args.root, ids)
