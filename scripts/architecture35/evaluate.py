"""Private CPU scoring of a single #35 checkpoint on the fixed #367 development tasks."""

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from mixture367 import tabicl_queries as queries
from mixture367.evaluate_arena import PANEL
from mixture367.mixture_validation import relative_skill

from r0.modules import comparison, model

from . import audit, frozen, initial, train

KEYS = ("did", "task", "source_sha256", "split_sha256")
IDENTITY = "c33b3b11489994550b9a98e31e3200829dd5a0554f9d88b958e4bb69f89eb965"


def check_panel(rows):
    ids = [[r[k] for k in KEYS] for r in rows]
    if hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest() != IDENTITY:
        raise ValueError("different panel identity or order")


def constant(context, classes, truth):
    if classes:
        freq = np.array([context.count(label) / len(context) for label in classes])
        y = np.eye(len(classes))[[classes.index(v) for v in truth]]
        return float(np.mean(np.sum((y - freq) ** 2, axis=1)))
    center = np.mean(context, dtype=np.float64)
    return math.sqrt(np.mean((np.array(truth, dtype=np.float64) - center) ** 2))


def scores(table, row, detail):
    episode = table.episode
    view = episode.predictor_view()
    context = view.context_targets
    truth = episode.query_targets
    simple = constant(context, view.classes, truth)
    extra = {}
    if view.task_type == "binary":
        counts = [context.count(k) for k in view.classes]
        index = int(np.argmin(counts))
        rare = np.asarray(truth) == view.classes[index]
        predicted = np.argmax(detail["values"], axis=1) == index
        extra.update(
            imbalanced=min(counts) / len(context) < 0.2,
            minority_recall=float(predicted[rare].mean()),
            majority_recall=float((~predicted[~rare]).mean()),
        )
    elif not view.classes:
        spread = np.std(truth, dtype=np.float64)
        extra.update(
            nrmse=row["error"] / spread, width90=np.diff(detail["bounds"], axis=1).mean() / spread
        )
    return dict(
        **row,
        **extra,
        simple=simple,
        skill=relative_skill(row["error"], simple),
        features=len(view.features),
        missing=table.missing,
        categorical=any(f.kind == "categorical" for f in view.features),
    )


def load(recipe, folder, step, *, starts=None):
    if recipe.method != "original" and (starts is not None or not folder):
        raise ValueError("use the exact starting weights or checkpoint from the paired worker")
    net = train.networks(recipe)
    if starts is not None:
        if step or folder is None:
            raise ValueError("initial weights require the first training segment at step zero")
        initial.from_receipts(net, recipe, starts, folder)
    elif step or folder:
        plan, result, records = audit.receipt(folder, allow_partial=step != recipe.steps)
        if plan["packet"]["recipe"] != recipe.record() or step > result["step"]:
            raise ValueError("unmatched or failed run")
        name = (
            "start.pt" if step == 0 else ("state.pt" if result["step"] == step else "midpoint.pt")
        )
        path = folder / name
        if result["files"][name] != frozen.sha(path):
            raise ValueError("corrupt weights")
        state = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
        if state["recipe"] != recipe.record() or state["step"] != step:
            raise ValueError("unmatched checkpoint content")
        net.load_state_dict(state["weights"], strict=True)
        stage = "checkpoint" if step else "open"
        expected = [r["fingerprint"] for r in records if r["stage"] == stage and r["step"] == step]
        if expected != [model.weight_fingerprint(net)]:
            raise ValueError("network differs from training log")
    return net.eval()


def evaluate(recipe, tables, out, *, step=0, folder=None, starts=None, replay=False):
    needs_folder = bool(step or starts or recipe.method != "original")
    if step not in (0, recipe.steps // 2, recipe.steps) or needs_folder != bool(folder):
        raise ValueError("unexpected step or missing training folder")
    torch.set_num_threads(1)
    net = load(recipe, folder, step, starts=starts)
    metadata = dict(recipe=recipe.record(), step=step, fingerprint=model.weight_fingerprint(net))
    path = out / "queries.json"
    if replay:
        previous = json.loads((out / "metrics.json").read_text())
        loaded = queries.read(path, metadata, previous["private_sha256"])
    else:
        out.mkdir(parents=True, exist_ok=False)
        loaded = [None] * 48
    rows, records, times = [], [], []
    for i, (spec, saved) in enumerate(zip(comparison.arena_panel(PANEL), loaded, strict=True), 1):
        table = comparison.arena_table(tables, spec)
        t0 = time.monotonic()
        row, detail = queries.dataset(table, net, saved=saved)
        times.append(time.monotonic() - t0)
        rows.append(scores(table, row, detail))
        records.append(detail)
        print(f"stage=development completed={i}/48 step={step} seconds={times[-1]:.3f}", flush=True)
    check_panel(rows)
    if replay:
        if previous["rows"] != rows or previous["model"] != metadata:
            raise ValueError("published metrics differ from private query replay")
        return previous
    digest = queries.write(path, metadata, records)
    report = dict(model=metadata, rows=rows, private_sha256=digest, predict_and_score_s=times)
    (out / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tables", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--profile", choices=train.PROFILES, required=True)
    parser.add_argument("--arm", choices=train.ARMS, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--method", choices=train.METHODS, default="original")
    parser.add_argument("--extend", action="store_true")
    parser.add_argument("--step", type=int, default=0)
    parser.add_argument("--folder", type=Path)
    parser.add_argument("--starts", type=Path, help="exact initial weights for --folder at step 0")
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    recipe = train.Recipe(
        args.arm, args.seed, args.profile, args.steps, args.method, extend=args.extend
    )
    evaluate(
        recipe,
        args.tables,
        args.out,
        step=args.step,
        folder=args.folder,
        starts=args.starts,
        replay=args.replay,
    )


if __name__ == "__main__":
    main()
