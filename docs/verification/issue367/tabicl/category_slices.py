"""Recheck category retention with the loaded model and score affected queries separately."""

import argparse
import json
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path
from statistics import fmean

import torch
from context_study import read
from mixture367 import mixture_schedule, nominal, tabicl_panel, tabicl_train
from mixture367.evaluate_arena import PANEL
from mixture367.mixture_validation import constant_error, metric
from mixture367.tabicl_transfer import load_run
from panel_study import NAMES, checked

from r0.modules import comparison, model


def packed_categories(view, config):
    indices = [i for i, f in enumerate(view.features) if f.kind == "categorical"]
    if not indices:
        return None
    return model.pack_input(view, config, torch.device("cpu")).category[:, indices]


def tally(counts, view, config):
    counts["tables"] += 1
    codes = packed_categories(view, config)
    if codes is None:
        return
    counts["categorical_tables"] += 1
    counts["categorical_features"] += codes.size(1)
    n = view.context_count
    rare = (codes[:n] == 2).any(0)
    counts["tables_over_capacity"] += int(rare.any())
    counts["columns_over_capacity"] += int(rare.sum())
    counts["query_cells"] += codes[n:].numel()
    for i, name in enumerate(("missing", "unknown", "pooled", "retained")):
        selected = codes[n:] == i if i < 3 else codes[n:] >= 3
        counts[name] += int(selected.sum())


def training(root, pool):
    by_run = {}
    for letter in "ab":
        key = f"screen-{letter}"
        aug = f"nominal-{letter}"
        net, plan, meta = load_run(root / key)
        other, changed, _ = load_run(root / aug)
        if changed != dict(plan, observation="nominal-v1") or net.packing != other.packing:
            raise ValueError("unmatched runs")
        by_run[key], by_run[aug] = Counter(), Counter()
        spec = meta["spec"]
        for i, row in enumerate(plan["training"]):
            n = mixture_schedule.training_context(spec, i // spec["batch"] + 1)
            x, _ = tabicl_train.sample(pool, row, n, spec["queries"])
            tally(by_run[key], x, net.packing)
            tally(by_run[aug], nominal.observe(x, i), net.packing)
            if (i + 1) % 512 == 0:
                print(f"seed={letter} checked={i + 1}", flush=True)
    return dict(capacity=net.packing.category_capacity, counts=by_run)


def query_groups(view, family, config):
    codes = packed_categories(view, config)[view.context_count :, 0]
    state, name = {
        "missing": (0, "missing"),
        "unseen": (1, "unknown"),
        "lookup-320": (2, "pooled"),
    }[family]
    if not ((codes == state) | (codes >= 3)).all():
        raise ValueError("unexpected category state")
    return {
        name: (codes == state).nonzero().flatten().tolist(),
        "retained": (codes >= 3).nonzero().flatten().tolist(),
    }


@torch.inference_mode()
def evaluate(root, gpu, tables):
    real = Counter()
    checks = {}
    expected = None
    for name in NAMES:
        net, _, metadata = load_run(gpu if name == "gpu" else root / name)
        data = read(root / f"{name}-panel.json")
        rows = checked(data, metadata["fingerprint"])
        if not real:
            for d in comparison.arena_panel(PANEL):
                tally(real, comparison.arena_table(tables, d).episode.predictor_view(), net.packing)
        scores = defaultdict(list)
        counts = Counter()
        for row in rows:
            family = row["family"]
            if family not in ("missing", "unseen", "lookup-320"):
                continue
            v, y = tabicl_panel.example(row["task"], family, row["draw"])
            p = net(v)
            if metric(p, y) != row["loss"] or constant_error(v, y, p) != row["constant"]:
                raise ValueError("replay changed")
            for key, indices in query_groups(v, family, net.packing).items():
                group = f"{family}/{key}"
                if not indices:
                    raise ValueError("empty group")
                truth = tuple(y[k] for k in indices)
                part = replace(p, values=p.values[indices])
                scores[group].append(
                    tabicl_panel.relative_skill(metric(part, truth), constant_error(v, truth, p))
                )
                counts[group] += len(indices)
        if len(scores) != 6 or any(len(s) != 24 for s in scores.values()):
            raise ValueError("incomplete replay")
        if checks and expected != counts:
            raise ValueError("different category splits")
        expected = counts
        checks[name] = {k: fmean(s) for k, s in scores.items()}
        print(f"checked={name}", flush=True)
    return dict(development=real, queries=expected, skill=checks)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--pool", type=Path)
    parser.add_argument("--tables", type=Path)
    parser.add_argument("--gpu", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.pool and not (args.tables or args.gpu):
        name, result = "training-categories", training(args.runs, args.pool)
    elif args.gpu and args.tables and not args.pool:
        name, result = "evaluation-categories", evaluate(args.runs, args.gpu, args.tables)
    else:
        parser.error("supply either a synthetic pool or a GPU checkpoint and development tables")
    with (args.runs / f"{name}.json").open("x") as stream:
        print(json.dumps(result, indent=2, allow_nan=False), file=stream)
