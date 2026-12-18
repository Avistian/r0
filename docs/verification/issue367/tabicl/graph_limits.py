"""Audit regression target scales on a fixed synthetic selection without resampling."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from context_study import read
from graph_signal import sources
from mixture367 import tabicl_train, training_windows
from official_reference import no_network
from replay_origins import sha

from r0.modules.model.lib.preprocessing import pack_targets


def context(targets):
    """Test raw residuals over the complete support, independently of forest OOB masks."""
    with np.errstate(over="ignore", invalid="ignore"):
        y = np.asarray(targets, dtype=np.float32)
        if y.shape != (3072,) or not np.isfinite(y).all():
            raise ValueError("invalid regression support")
        squares = np.square(y - y.mean())
        if not np.isfinite(squares).all():
            raise ValueError("individual squared support residual overflow")
        if not np.isfinite(squares.mean()):
            raise ValueError("FP32 support residual reduction overflow")
    maximum = float(np.abs(y).max())
    # If both target and prediction lie in [-maximum, maximum], the exact
    # sum of 3072 squared residuals is at most 3072 * (2 * maximum)**2.
    ratio = y.size * (2 * maximum) ** 2 / float(np.finfo(np.float32).max)
    return dict(max_abs=maximum, bound_ratio=ratio, distinct=int(np.unique(y).size))


def window(view, targets):
    """Match the quantile loss's FP64 location/scale arithmetic and FP32 output."""
    if len(view.context_targets) != 768 or len(targets) != 256 or view.task_type != "regression":
        raise ValueError("expected a full regression window")
    support, center, scale = pack_targets(view, torch.device("cpu"))
    raw = torch.tensor(targets, dtype=torch.float64)
    z = ((raw - center) / scale).float().abs()
    if not torch.isfinite(z).all() or not torch.isfinite(support).all():
        raise ValueError("nonfinite normalized regression target")
    return dict(
        scale=scale,
        distinct=int(np.unique(np.asarray(view.context_targets, dtype=np.float32)).size),
        packed_distinct=int(torch.unique(support).numel()),
        context_max=float(support.abs().max()),
        query_max=float(z.max()),
        raw_query_max=float(raw.abs().max()),
        above10=int((z > 10).sum()),
        above100=int((z > 100).sum()),
    )


def distribution(entries, key):
    values = np.array([e[key] for e in entries], dtype=np.float64)
    return dict(
        minimum=float(values.min()),
        median=float(np.median(values)),
        p99=float(np.quantile(values, 0.99)),
        maximum=float(values.max()),
    )


def support_counts(records, key):
    return dict(
        **distribution(records, key),
        constant=sum(r[key] == 1 for r in records),
        two_values=sum(r[key] == 2 for r in records),
        ten_or_fewer=sum(r[key] <= 10 for r in records),
    )


def summarize(digest, values, contexts, windows):
    if (
        digest != values["source_sha256"]
        or values["split"] != "synthetic training"
        or values["diagnostic_only"] is not True
    ):
        raise ValueError("different source for packed audit")
    reference = values["tasks"]["regression"]
    counts = dict(
        views=len(windows),
        queries=256 * len(windows),
        query_targets_beyond_10sd=sum(w["above10"] for w in windows),
        query_targets_beyond_100sd=sum(w["above100"] for w in windows),
    )
    if (
        not contexts
        or len(contexts) * 4 != len(windows)
        or any(n != reference[k] for k, n in counts.items())
    ):
        raise ValueError("regression counts disagree with packed audit")
    return dict(
        diagnostic_only=True,
        split="synthetic training",
        source_sha256=digest,
        tables=len(contexts),
        **counts,
        distinct_targets=dict(
            tables=support_counts(contexts, "distinct"),
            windows=support_counts(windows, "distinct"),
            packed=support_counts(windows, "packed_distinct"),
            collapsed_to_two=sum(w["distinct"] > 2 and w["packed_distinct"] == 2 for w in windows),
        ),
        max_abs_raw_support=distribution(contexts, "max_abs"),
        squared_sum_bound_over_fp32_max=distribution(contexts, "bound_ratio"),
        bounds_over_half_range=sum(c["bound_ratio"] > 0.5 for c in contexts),
        normalized_support_max=distribution(windows, "context_max"),
        normalized_query_max=distribution(windows, "query_max"),
        raw_query_max=distribution(windows, "raw_query_max"),
        scale=distribution(windows, "scale"),
    )


def audit(root, packed, published):
    rows, provenance = sources(root, None if published else read(root.with_suffix(".json")))
    key = provenance["index_sha256" if published else "selection_sha256"]
    contexts = []
    windows = []
    for row, task, classes, _ in rows:
        if task != "regression":
            continue
        full, labels = tabicl_train.sample(root, row, 3072, 1024)
        if full.task_type != task or classes or full.classes:
            raise ValueError("unexpected regression source")
        contexts.append(context(full.context_targets))
        windows.extend(
            window(view, targets)
            for view, targets in training_windows.views(full, labels, range(4))
        )
        if len(contexts) % 512 == 0:
            print(f"regression_tables={len(contexts)}", flush=True)
    result = summarize(key, read(packed), contexts, windows)
    result["packed_sha256"] = sha(packed.read_bytes())
    return result


def save(path, result):
    """Keep the original units even for ratios several orders below 1e-8."""
    data = json.dumps(result, allow_nan=False, separators=(",", ":"))
    with path.open("x") as stream:
        print(data, file=stream)


if __name__ == "__main__":
    sys.addaudithook(no_network)
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--values", type=Path, required=True)
    parser.add_argument("--published", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    save(args.out, audit(args.root, args.values, args.published))
