"""Reproducible CPU comparison on pinned synthetic Native tables. No provider access."""

import argparse
import hashlib
import io
import json
import math
from collections import Counter
from dataclasses import replace
from pathlib import Path
from statistics import fmean

import numpy as np
import torch

from r0.modules import delivery, model
from r0.modules.episodes import CompactPredictorView

from .pilot import validate
from .pilot_context import active_vocabulary
from .similarity import VARIANTS, SimilarityLearner

PINS = Path(__file__).resolve().parents[2] / "docs/verification/issue367/assembly/supply/pins.json"
TASKS = ("binary", "multiclass", "regression")
SEEDS = (36701, 36702)
TRAIN, TEST, CONFIRM, BATCH = 1536, 384, 256, 4


def inventory(pool, seed):
    pin = json.loads(PINS.read_bytes())["native"]
    validate(pool, pin)
    rows = [
        r
        for r in map(json.loads, (pool / "selection.jsonl").read_text().splitlines())
        if r["slot"] is not None
    ]
    if len(rows) != 10000 or len({r["source_sha256"] for r in rows}) != len(rows):
        raise ValueError("unexpected Native inventory")
    # Keep entire generator blocks out of optimization for both seeds.
    rng = np.random.default_rng(seed)
    train = [r for r in rows if r["block"] <= 95]
    test = [r for r in rows if r["block"] > 95]
    rng.shuffle(train)
    np.random.default_rng(367).shuffle(test)
    if len(train) < TRAIN or len(test) < TEST + CONFIRM:
        raise ValueError("short Native split")
    return train, test


def split(pool, seed, *, confirmation=False):
    train, test = inventory(pool, seed)
    return train[:TRAIN], test[TEST : TEST + CONFIRM] if confirmation else test[:TEST]


def episode(pool, row, queries):
    data = (pool / "ready" / (row["identity"] + ".npz")).read_bytes()
    if hashlib.sha256(data).hexdigest() != row["sha256"]:
        raise ValueError("changed synthetic table")
    e = delivery.read_compact_episode(io.BytesIO(data))
    v = e.view
    if e.episode_id != row["identity"] or v.context_count != 3072 or len(v.query_ids) != 1024:
        raise ValueError("unexpected episode or split")
    n = v.context_count + queries
    view = CompactPredictorView(
        v.task_type,
        v.features,
        v.values[:n],
        v.tags[:n],
        v.strings,
        v.row_ids[:n],
        v.context_count,
        v.context_targets,
        v.classes,
        v.class_provenance,
    )
    # Fit the capacity-only vocabulary on context, validating only the query
    # prefix being used. The declared source schema still validates the full file.
    selected = replace(e, view=view, query_targets=e.query_targets[:queries])
    if row.get("vocabulary") != "declared":
        selected = active_vocabulary(selected)
    return selected.view, selected.query_targets


def error(pred, targets):
    if pred.classes:
        y = torch.tensor([pred.classes.index(y) for y in targets], device=pred.values.device)
        truth = torch.nn.functional.one_hot(y, len(pred.classes))
        return (pred.values - truth).square().sum(1).mean()
    y = torch.tensor(targets, dtype=torch.float64, device=pred.values.device)
    return ((pred.values[:, 0] - y) / pred.target_scale).square().mean()


def train_models(pool, rows, seed):
    nets = {k: SimilarityLearner(k, seed) for k in VARIANTS}
    opts = {
        k: torch.optim.AdamW(net.parameters(), lr=0.003) for k, net in nets.items() if k != "kernel"
    }
    for i, row in enumerate(rows, 1):
        view, targets = episode(pool, row, 64)
        for k, opt in opts.items():
            net = nets[k]
            loss = error(net(view), targets)
            (loss / BATCH).backward()
            if i % BATCH == 0:
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1, error_if_nonfinite=True)
                opt.step()
                opt.zero_grad(set_to_none=True)
        if i % 128 == 0:
            print(f"seed={seed} training={i}/{len(rows)}", flush=True)
    return nets


@torch.inference_mode()
def evaluate(pool, rows, nets, *, queries=128):
    results = []
    for i, row in enumerate(rows, 1):
        view, targets = episode(pool, row, queries)
        losses = {}
        for k, net in nets.items():
            loss = float(error(net.eval()(view), targets))
            losses[k] = math.sqrt(loss) if view.task_type == "regression" else loss
        results.append(
            dict(identity=row["identity"], task=view.task_type, block=row["block"], **losses)
        )
        if i % 64 == 0:
            print(f"held_out={i}/{len(rows)}", flush=True)
    return results


def summarize(rows, variant):
    if any(row["task"] not in TASKS for row in rows):
        raise ValueError("unknown task")
    gains = {}
    for task in TASKS:
        group = [r for r in rows if r["task"] == task]
        if len(group) < 20 or any(
            not math.isfinite(r[k]) or r[k] < 0 for r in group for k in (variant, "kernel")
        ):
            raise ValueError("insufficient coverage or invalid losses")
        base = fmean(r["kernel"] for r in group)
        if base <= 0:
            raise ValueError("zero kernel loss")
        gains[task] = 1 - fmean(r[variant] for r in group) / base
    gain = fmean(gains.values())
    return dict(
        relative_gain=gains,
        macro_gain=gain,
        wins=sum(r[variant] < r["kernel"] for r in rows),
        passed=gain >= 0.05 and min(gains.values()) > 0,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pool", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir()
    torch.set_num_threads(1)
    results = {}
    for seed in SEEDS:
        train, test = split(args.pool, seed)
        nets = train_models(args.pool, train, seed)
        rows = evaluate(args.pool, test, nets)
        summary = {k: summarize(rows, k) for k in VARIANTS[1:]}
        print(seed, summary, flush=True)
        for k, net in nets.items():
            np.savez(
                args.out / f"{seed}-{k}.npz",
                **{key: x.numpy() for key, x in net.state_dict().items()},
            )
        results[seed] = dict(
            summary=summary,
            counts=Counter(r["task"] for r in rows),
            weights={k: model.weight_fingerprint(v) for k, v in nets.items()},
        )
        (args.out / f"{seed}.json").write_text(
            json.dumps(dict(train=[r["identity"] for r in train], test=rows), allow_nan=False)
        )
    passed = [k for k in VARIANTS[1:] if all(s["summary"][k]["passed"] for s in results.values())]
    report = dict(
        status="PASS" if passed else "HOLD",
        qualified=passed,
        launch_authorized=False,
        publication=json.loads(PINS.read_bytes())["native"],
        seeds=results,
    )
    (args.out / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
