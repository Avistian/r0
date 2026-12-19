"""Isolate the information in known query categories beyond the usual 32-level cap."""

import argparse
import hashlib
import json
import sys
import time
from collections import Counter
from dataclasses import replace
from pathlib import Path

import numpy as np
import support_curve as curve
import torch
from check_retention import predict
from official_reference import no_network

from r0.modules import model

PANEL = "ef27dd8c3a27a304a7e168a6f32081183d6f619a57e3d9d6353be5c5e994f9b3"
TASKS = ("binary", "multiclass", "regression")
LABELS = tuple(k for k in curve.WEIGHTS if not k.startswith("v2-new-"))


def intervention(view, draw):
    """Select and shuffle from context and query features alone."""
    counts = {
        j: Counter(r.values[j] for r in view.context if r.values[j] is not None)
        for j, f in enumerate(view.features)
        if f.kind == "categorical"
    }
    (j,) = [i for i, levels in counts.items() if len(levels) > 32]
    levels = counts[j]
    pooled = set(sorted(levels, key=lambda x: (-levels[x], x))[32:])
    pool = [i for i, q in enumerate(view.queries) if q.values[j] in pooled]
    unknown = sum(q.values[j] not in levels and q.values[j] is not None for q in view.queries)
    rng = np.random.default_rng([36710, TASKS.index(view.task_type), draw])
    rows = list(view.queries)
    for i, source in zip(pool, rng.permutation(pool), strict=True):
        token = view.queries[source].values[j]
        values = rows[i].values
        rows[i] = replace(rows[i], values=(*values[:j], token, *values[j + 1 :]))
    edited = sum(r != q for r, q in zip(rows, view.queries, strict=True))
    if not edited:
        raise ValueError("unmodified questions")
    info = dict(pooled=len(pool), unknown=unknown, changed=edited)
    return j, replace(view, queries=tuple(rows)), info


def check_inputs(view, shuffled, column, config):
    if (
        config.category_capacity != 32
        or replace(shuffled, queries=view.queries) != view
        or shuffled.query_ids != view.query_ids
    ):
        raise ValueError("different experiment or row order")
    expected = torch.zeros((view.row_count, len(view.features)), dtype=torch.bool)
    for i, (q, r) in enumerate(zip(view.queries, shuffled.queries, strict=True)):
        if q.values[:column] + q.values[column + 1 :] != r.values[:column] + r.values[column + 1 :]:
            raise ValueError("changed another feature")
        expected[view.context_count + i, column] = q.values[column] != r.values[column]
    if not expected.any() or Counter(q.values[column] for q in view.queries) != Counter(
        q.values[column] for q in shuffled.queries
    ):
        raise ValueError("expected a permutation of the query levels")
    for keep in (False, True):
        x, y = (
            model.pack_input(v, config, torch.device("cpu"), all_categories=keep)
            for v in (view, shuffled)
        )
        if x.record != y.record or any(
            not torch.equal(getattr(x, k), getattr(y, k))
            for k in ("numeric", "targets", "kinds", "state")
        ):
            raise ValueError("changed packed features, labels or normalization")
        changes = x.category != y.category
        if keep:
            if not torch.equal(changes, expected) or (x.category[expected] < 3).any():
                raise ValueError("expected distinct known categories")
        elif changes.any() or (x.category[expected] != 2).any():
            raise ValueError("changed a value visible with the usual cap")
    return expected[view.context_count :, column]


def level_loss(view, y, j, unit):
    """Positive control that knows the relevant feature. Never used by a transformer."""
    if view.classes:
        eye = np.eye(len(view.classes))
        values = eye[[view.classes.index(v) for v in view.context_targets]]
        truth = eye[[view.classes.index(v) for v in y]]
    else:
        values = np.asarray(view.context_targets, dtype=float)
        truth = np.asarray(y, dtype=float)
    prior = values.mean(axis=0)
    tokens = np.array([r.values[j] for r in view.context])
    result = []
    for q in view.queries:
        rows = values[tokens == q.values[j]]
        result.append((rows.sum(axis=0) + prior) / (len(rows) + 1))
    square = (np.array(result) - truth) ** 2
    if view.classes:
        return float(square.sum(axis=1).mean())
    return float(np.sqrt(square.mean()) / unit)


SHUFFLE = "5a9cbbbc605ffd274449ecc2123fc9c585c99df399229614f649162950407b04"


def movement(intact, shuffled, changed, unit):
    """Total variation for class probabilities or a change in standardized point prediction."""
    distance = (intact.values[changed].double() - shuffled.values[changed].double()).abs()
    return float(distance.sum(dim=1).mean() / (2 if intact.classes else unit))


@torch.inference_mode()
def measure(net, key, anchor):
    views, truth, unit, identity = curve.inputs(key, anchor)
    view = views[-1]
    sub = net.select(view)
    j, shuffled, info = intervention(view, key[2])
    changed = check_inputs(view, shuffled, j, sub.packing)
    intact, other = (predict(sub, v, True)[0] for v in (view, shuffled))
    if not torch.equal(intact.raw[~changed], other.raw[~changed]):
        raise ValueError("the intervention affected predictions on untouched questions")
    return dict(
        task=key[0],
        draw=key[2],
        proof=[identity, curve.identity(shuffled, truth), j, info],
        baseline=curve.stress.constant(views[1], truth, unit),
        movement=movement(intact, other, changed, unit),
        lookup=[level_loss(x, truth, j, unit) for x in (view, shuffled)],
        model=[
            curve.checked_loss(view, truth, intact, unit),
            curve.checked_loss(shuffled, truth, other, unit),
        ],
    )


def run(root, label, out):
    if out.exists() or out.is_symlink():
        raise ValueError("fresh output required")
    torch.set_num_threads(1)
    net = curve.load(root, label)
    rows = []
    start = time.monotonic()
    for key, anchor in zip(curve.stress.schedule(), curve.reference(root), strict=True):
        if key[1] == "rare":
            rows.append(measure(net, key, anchor))
            print(f"model={label} tables={len(rows)}/24 seconds={time.monotonic() - start:.1f}")
    if (
        len(rows) != 24
        or curve.digest([r["proof"][0] for r in rows]) != PANEL
        or curve.digest([r["proof"] for r in rows]) != SHUFFLE
        or model.weight_fingerprint(net) != curve.WEIGHTS[label]
    ):
        raise ValueError("changed synthetic tasks, permutation or weights")
    receipt = dict(
        label=label,
        weights=curve.WEIGHTS[label],
        panel=PANEL,
        shuffle=SHUFFLE,
        diagnostic_only=True,
        rows=rows,
    )
    with out.open("x") as stream:
        json.dump(receipt, stream, sort_keys=True, allow_nan=False, separators=(",", ":"))
    print("verified", hashlib.sha256(out.read_bytes()).hexdigest())


if __name__ == "__main__":
    sys.addaudithook(no_network)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--label", choices=LABELS, required=True)
    parser.add_argument("--out", type=Path, required=True)
    run(**vars(parser.parse_args()))
