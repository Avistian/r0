"""A local synthetic development panel disjoint from all r0 graph training draws."""

import argparse
import sys
from pathlib import Path

import numpy as np
from audit_typed_graph import inspect, stream
from encoding_study import save
from mixture367 import mixture_validation as metrics
from mixture367 import nominal, typed_schedule
from official_reference import no_network

from r0.modules.episodes import CompactPredictorView

START = 432
STOP = 624
CELLS = 48


def window(slot):
    if type(slot) is not int or not START <= slot < STOP:
        raise ValueError("unexpected graph development address")
    return (slot - START) // CELLS


def separate(records, training):
    if [req.slot for _, req in records] != list(range(START, STOP)):
        raise ValueError("incomplete or duplicated graph development addresses")
    keys = typed_schedule.KEYS
    used = {r[k] for r in training for k in keys}
    seen = {r[k] for r, _ in records for k in keys}
    if used.intersection(seen) or len(seen) != (STOP - START) * len(keys):
        raise ValueError("overlap on the graph development panel")


def shuffle_queries(view, seed):
    mask = np.array([f.kind == "categorical" for f in view.features])
    if not mask.any():
        return view
    if not np.all(view.tags[:, mask] == 3):
        raise ValueError("expected observed graph categories")
    c = view.context_count
    order = np.random.default_rng([36767, seed]).permutation(view.row_count - c)
    values = view.values.copy()
    values[c:, mask] = view.values[c:][order][:, mask]
    return CompactPredictorView(
        view.task_type,
        view.features,
        values,
        view.tags,
        view.strings,
        view.row_ids,
        c,
        view.context_targets,
        view.classes,
        view.class_provenance,
    )


def variants(view, seed):
    if not any(f.kind == "categorical" for f in view.features):
        return {"typed": view, "shuffled": view, "codes": view}
    return dict(typed=view, shuffled=shuffle_queries(view, seed), codes=nominal.graph_codes(view))


def score(net, view, targets, seed):
    results = {}
    normalization = None
    for label, inputs in variants(view, seed).items():
        if inputs is view and label != "typed":
            results[label] = results["typed"]
            continue
        pred = net(inputs)
        if pred.query_ids != view.query_ids or pred.classes != view.classes:
            raise ValueError("unexpected query or class order")
        key = pred.target_scale, pred.target_location
        if label == "typed":
            results["constant"] = metrics.constant_error(view, targets, pred)
            normalization = key
        elif key != normalization:
            raise ValueError("different target normalization")
        results[label] = metrics.metric(pred, targets)
    return results


def audit(root):
    header, _, records = stream(root)
    separate(records, [])
    if (
        header["start"] != START
        or header["stop"] != STOP
        or header["attempts"] != 128
        or "overflow_driver" not in header
        or set(range(START, STOP)).intersection(typed_schedule.addresses())
    ):
        raise ValueError("different graph development draw")
    result = inspect(root)
    totals = result["accepted"]
    if (
        totals["tables"] != 192
        or totals["categorical_tables"] != 144
        or any(totals[f"{k}_views"] != 256 for k in ("binary", "multiclass", "regression"))
    ):
        raise ValueError("unexpected development tasks or features")
    return dict(result, split="synthetic development", scored_windows=192, scored_queries=49152)


if __name__ == "__main__":
    sys.addaudithook(no_network)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    save(args.out, audit(args.root))
