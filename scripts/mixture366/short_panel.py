"""Fresh reference, anchor and unchanged fallback with a short context and 64 query rows."""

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
from replicate import recipes, requested
from report import gates, summary, support
from screen import schedule, score
from shortlist import assemble

REPEAT = (36700, 28800)
PANELS = {192: (36670, 18000), 256: (36680, 21600), 384: (36690, 25200)}


def run(root, folder, context, seed, offset):
    shape = (context + 64, context)
    plans = recipes(folder)
    ids = requested(plans, seed)
    control = root / "control"
    control.mkdir()
    torch.set_num_threads(1)
    with mp.get_context("fork").Pool(5) as pool:
        pool.map(produce, [("control", i, control, 60, seed, *shape) for i in ids], chunksize=1)
        with (root / "short_control.jsonl").open("x") as f:
            for r in pool.imap(evaluate, ((root, seed, i, "argmax", *shape) for i in ids)):
                print(json.dumps(r, allow_nan=False), file=f)
        for name in ("anchor", "baseline", "incumbent"):
            recipe = folder / "incumbent.json" if name == "incumbent" else name
            jobs = ((root, *j, *shape) for j in schedule(recipe, offset))
            with (root / f"{name}.jsonl").open("x") as f:
                for r in pool.imap(score, jobs, chunksize=4):
                    print(json.dumps(r, allow_nan=False), file=f)


def load_panel(root, folder, context, seed, offset):
    if (seed, offset) != PANELS[context] and (context != 192 or (seed, offset) != REPEAT):
        raise ValueError("unexpected short context partition")
    groups = defaultdict(dict)
    plans = recipes(folder)
    for i, r in zip(requested(plans, seed), ledger(root / "short_control.jsonl"), strict=True):
        if (
            r["address"] != i
            or r["seed"] != seed
            or r["context"] != context
            or r["rows"] != context + 64
        ):
            raise ValueError("control mismatch")
        groups[r["family"], "argmax", i // 576 + 1][i % 12] = r

    if len(groups) != 10 or any(len(group) != 12 for group in groups.values()):
        raise ValueError("incomplete short catalogue")
    anchor = scheduled(root, "anchor", "anchor", offset)
    base = scheduled(root, "incumbent", folder / "incumbent.json", offset)
    panel = dict(native=scheduled(root, "baseline", "baseline", offset), incumbent=base)
    if any(
        (r["rows"], r["context"]) != (context + 64, context)
        for rows in [anchor, *panel.values()]
        for r in rows
    ):
        raise ValueError("shape mismatch")
    for name, plan in plans.items():
        panel[name] = assemble(base, groups, plan)
    return panel, anchor


def audit(root, folder, context, seed, offset):
    panel, anchor = load_panel(root, folder, context, seed, offset)
    results = {}
    # The existing support function also reports CC18 hits. Use no external rows
    # here, since the real descriptors were measured at a different context size.
    hits = support(panel, anchor, {}, True)
    for name, rows in panel.items():
        s = summary(rows)
        results[name] = dict(counts=s, after=hits[name], checks=gates(s, hits[name]))
    return dict(
        seed=seed,
        context=context,
        offset=offset,
        recipe=digest(folder / "best.json"),
        ledgers={p.name: digest(p) for p in sorted(root.glob("*.jsonl"))},
        profiles=results,
    )


if __name__ == "__main__":
    warnings.filterwarnings("ignore", message="X does not have valid feature names")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--audit", action="store_true")
    parser.add_argument("--context", type=int, choices=tuple(PANELS), default=192)
    parser.add_argument("--repeat", action="store_true")
    args = parser.parse_args()
    if args.repeat and args.context != 192:
        parser.error("repeat only defined for context 192")
    partition = REPEAT if args.repeat else PANELS[args.context]
    if not args.audit:
        run(args.root, args.folder, args.context, *partition)
    print(json.dumps(audit(args.root, args.folder, args.context, *partition), indent=1))
