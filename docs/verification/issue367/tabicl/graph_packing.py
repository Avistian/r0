"""Measure category information after the actual model preprocessing on each training view."""

import argparse
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean

import numpy as np
import torch
from audit_typed_graph import stream
from context_study import read
from encoding_study import save
from graph_signal import shuffle
from learn_typed_graph import example
from mixture367.mixture_validation import relative_skill
from official_reference import no_network
from replay_origins import sha
from sklearn.tree import DecisionTreeRegressor

from r0.modules import model
from r0.modules.model.lib.preprocessing import pack

MODES = ("codes", "rank", "unlimited")


def encoder():
    # The rank values and packing policy are shared by all sizes and require no trained weights.
    net = model.TabICLv2(
        model.TabICLv2Config(profile="cpu", v2_layout=True),
        rng=torch.Generator().manual_seed(36701),
    )
    if net.packing.category_capacity != 32 or net.support is not None:
        raise ValueError("unexpected category policy")
    return net.eval()


@torch.inference_mode()
def representations(net, typed, coded):
    c = typed.context_count
    if (
        c != 768
        or typed.row_count != 1024
        or c != coded.context_count
        or typed.row_ids != coded.row_ids
        or typed.classes != coded.classes
        or typed.context_targets != coded.context_targets
        or [f.name for f in typed.features] != [f.name for f in coded.features]
        or any(f.kind != "continuous" for f in coded.features)
        or np.any(coded.tags != 1)
    ):
        raise ValueError("expected matched training views")
    device = torch.device("cpu")
    rank = pack(typed, net.packing, device)
    complete = pack(typed, net.packing, device, all_categories=True)
    codes = pack(coded, net.packing, device)
    pooled = rank.category == 2
    inputs = {
        k: net._values(v).numpy() for k, v in zip(MODES, (codes, rank, complete), strict=True)
    }
    numeric = rank.kinds.numpy() != 3
    if not torch.equal(pooled, rank.category != complete.category) or any(
        not np.isfinite(a).all() or not np.array_equal(a[:, numeric], inputs["rank"][:, numeric])
        for a in inputs.values()
    ):
        raise ValueError("unmatched category cap or different numeric cells")
    return inputs, dict(
        above_32=int(pooled[:c].any(0).sum()),
        pooled_context=int(pooled[:c].sum()),
        pooled_query=int(pooled[c:].sum()),
        novel_query=int((rank.category[c:] == 1).sum()),
    )


def evaluate(net, typed, coded, targets, seed):
    inputs, counts = representations(net, typed, coded)
    c = typed.context_count
    if len(targets) != 256:
        raise ValueError("expected the actual training query window")
    labels = (*typed.context_targets, *targets)
    if typed.classes:
        y = np.eye(len(typed.classes))[[typed.classes.index(k) for k in labels]]
    else:
        y = np.asarray(labels, dtype=np.float64)[:, None]
        y /= np.max(np.abs(y[:c])) or 1
    mask = np.array([f.kind == "categorical" for f in typed.features])

    def error(pred):
        value = float(np.square(y[c:] - pred).sum(1).mean())
        return value if typed.classes else np.sqrt(value)

    baseline = error(y[:c].mean(0))

    def score(x):
        learner = DecisionTreeRegressor(max_depth=10, min_samples_leaf=8, random_state=seed)
        learner.fit(x[:c], y[:c])

        def predict(q):
            return relative_skill(error(learner.predict(q).reshape(len(q), -1)), baseline)

        q = x[c:]
        skill = predict(q)
        rng = np.random.default_rng([36748, seed])
        drop = skill - fmean(predict(shuffle(q, mask, rng)) for _ in range(8)) if mask.any() else 0
        return dict(skill=skill, drop=drop)

    scores = {name: score(x) for name, x in inputs.items()}
    if not mask.any() and any(a != scores["rank"] for a in scores.values()):
        raise ValueError("numeric negative control changed")
    if not counts["above_32"] and scores["rank"] != scores["unlimited"]:
        raise ValueError("raising an unused ceiling changed a prediction")
    return dict(counts=counts, scores=scores, categorical=bool(mask.any()))


def summary(rows):
    by_graph = defaultdict(list)
    for r in rows:
        by_graph[r["slot"]].append(r)
    means = {}
    for mode in MODES:
        means[mode] = {
            key: fmean(r["scores"][mode][key] for r in rows) for key in ("skill", "drop")
        }
    gains = {}
    for mode in ("codes", "unlimited"):
        per_table = np.asarray(
            [
                fmean(r["scores"][mode]["skill"] - r["scores"]["rank"]["skill"] for r in group)
                for group in by_graph.values()
            ]
        )
        rng = np.random.default_rng(36749)
        sampled = rng.choice(per_table, (10000, len(per_table)), replace=True).mean(1)
        gains[mode + "_minus_rank"] = dict(
            gain=float(per_table.mean()), interval=np.quantile(sampled, [0.025, 0.975]).tolist()
        )
    return dict(tables=len(by_graph), views=len(rows), scores=means, paired_table_differences=gains)


def study(root, audit):
    _, outcomes, accepted = stream(root)
    if (
        outcomes != audit["outcomes"]
        or len(accepted) != 384
        or sha((root / "selection.jsonl").read_bytes()) != audit["selection_sha256"]
    ):
        raise ValueError("unexpected graph sample")
    rows = []
    counts = Counter()
    net = encoder()
    for i, (r, req) in enumerate(accepted, 1):
        for window in range(4):
            record = dict(r, window=window)
            typed, y = example(root, record, "typed")
            coded, original = example(root, record, "codes")
            if y != original:
                raise ValueError("different synthetic labels")
            result = evaluate(net, typed, coded, y, req.seed + window)
            counts.update(result["counts"])
            rows.append(dict(slot=req.slot, task=req.task, **result))
        if i % 24 == 0:
            print(f"packing={i}/384 views={len(rows)}", flush=True)
    affected = [r for r in rows if r["counts"]["above_32"]]
    if (
        counts["above_32"] != audit["accepted"]["columns_above_32"]
        or len(affected) != audit["accepted"]["views_above_32"]
    ):
        raise ValueError("unexpected number of affected training inputs")
    cat = [r for r in rows if r["categorical"]]
    return dict(
        split="synthetic training",
        diagnostic_only=True,
        selection_sha256=audit["selection_sha256"],
        counts=counts,
        all=summary(rows),
        categorical=summary(cat),
        pooled=summary(affected),
        tasks={
            task: summary([r for r in cat if r["task"] == task])
            for task in ("binary", "multiclass", "regression")
        },
    )


if __name__ == "__main__":
    sys.addaudithook(no_network)
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    save(args.out, study(args.root, read(args.audit)))
