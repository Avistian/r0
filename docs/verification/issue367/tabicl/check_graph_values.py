"""Audit what the v2 learner receives from an admitted draw, without selecting on queries."""

import argparse
import sys
from collections import Counter
from functools import cache
from pathlib import Path

import numpy as np
import torch
from audit_typed_graph import stream
from context_study import read
from encoding_study import save
from graph_packing import encoder
from graph_pool import ordered
from graph_pool import published as publication
from mixture367 import tabicl_train, training_windows
from official_reference import no_network
from replay_origins import sha

from r0.modules.model.lib.preprocessing import pack

TASKS = ("binary", "multiclass", "regression")


def level_counts(view, packed, values):
    """Independently count string frequencies, then check every code and standardized value."""
    c = view.context_count
    codes = packed.category.numpy()
    k = 0
    stats = Counter()
    for j, feature in enumerate(view.features):
        if feature.kind == "continuous":
            if np.any(view.tags[:, j] != 1) or np.any(codes[:, j]):
                raise ValueError("unexpected continuous observation")
            continue
        if feature.kind != "categorical" or np.any(view.tags[:, j] != 3):
            raise ValueError("unexpected categorical observation")
        k += 1
        tokens = [view.strings[i] for i in view.values[:, j].astype(int).tolist()]
        freq = Counter(tokens[:c])
        # Counter resolves ties by encounter order. Seed it with the sorted visible tokens.
        order = Counter(dict(sorted(freq.items()))).most_common(32)
        ranks = {v: i for i, (v, _) in enumerate(order, 3)}
        expected = np.asarray([ranks.get(v, 2 if v in freq else 1) for v in tokens])
        if not np.array_equal(expected, codes[:, j]):
            raise ValueError("context rank, novel or pooled category changed")
        support = expected[:c][expected[:c] >= 3]
        z = (expected - support.mean()) / max(support.std(), 1e-3)
        z[expected < 3] = 0
        if not np.allclose(z.clip(-10, 10), values[:, j], rtol=2e-5, atol=2e-5):
            raise ValueError("different standardized category rank")
        stats.update(
            support_levels=len(freq),
            retained_levels=len(ranks),
            constant_categories=int(len(freq) == 1),
            above_32=int(len(freq) > 32),
            zero_range_categories=int(np.ptp(values[:c, j]) == 0),
        )
    return dict(
        category_columns=k,
        typed_views=int(k > 0),
        category_context_cells=c * k,
        category_query_cells=(view.row_count - c) * k,
        pooled_context=int(np.sum(codes[:c] == 2)),
        pooled_query=int(np.sum(codes[c:] == 2)),
        novel_query=int(np.sum(codes[c:] == 1)),
        **stats,
    )


def label_counts(view, targets, packed):
    if len(targets) != 256 or len(view.context_targets) != 768:
        raise ValueError("wrong number of targets")
    if view.classes:
        counts = Counter(view.context_targets)
        if (
            set(counts) != set(view.classes)
            or set(targets) - set(counts)
            or packed.targets.tolist() != [view.classes.index(v) for v in view.context_targets]
        ):
            raise ValueError("bad class target or support coverage")
        return dict(
            single_label_queries=int(len(set(targets)) == 1),
            query_missing_classes=int(len(set(targets)) < len(view.classes)),
            minority_below_20pct=int(len(counts) == 2 and min(counts.values()) < 0.2 * 768),
            first_label_context=counts[view.classes[0]],
            first_label_query=targets.count(view.classes[0]),
        )
    y = np.asarray(targets, dtype=np.float64)
    with np.errstate(over="ignore", invalid="ignore"):
        z = ((y - packed.location) / packed.scale).astype(np.float32)
    if not np.isfinite(z).all() or not torch.isfinite(packed.targets).all():
        raise ValueError("nonfinite normalized regression target")
    return dict(
        query_targets_beyond_10sd=int(np.sum(np.abs(z) > 10)),
        query_targets_beyond_100sd=int(np.sum(np.abs(z) > 100)),
        constant_regression_targets=int(np.ptp(packed.targets.numpy()) == 0),
    )


@torch.inference_mode()
def first_row(values):
    """First occurrence of each exact feature vector. Treat signed zeros as equal."""
    data = np.array(values, copy=True, order="C")
    if data.ndim != 2 or not data.shape[1] or data.dtype.kind != "f" or not np.isfinite(data).all():
        raise ValueError("invalid input to row comparison")
    data[data == 0] = 0
    records = data.view(np.dtype((np.void, data.strides[0]))).ravel()
    _, first, groups = np.unique(records, return_index=True, return_inverse=True)
    return first[groups]


def row_overlap(view, targets, values):
    """Count queries, including repeated queries, instead of counting matching pairs."""
    c = len(view.context_targets)
    labels = np.asarray([*view.context_targets, *targets])
    raw = first_row(view.values)
    encoded = first_row(values)
    if (
        raw.shape != labels.shape
        or encoded.shape != labels.shape
        or np.any(encoded[raw] != encoded)
    ):
        raise ValueError("same raw input mapped to different learner values")
    new = (encoded[c:] < c) & (raw[c:] >= c)
    result = dict(new_matching_queries=int(new.sum()), views_new_matches=int(new.any()))
    for kind, first in (("raw", raw), ("encoded", encoded)):
        disagree = np.zeros(len(labels), dtype=bool)
        support = first[:c]
        disagree[support[labels[support] != labels[:c]]] = True
        queries = first[c:]
        match = queries < c
        conflict = disagree[queries]
        correct = match & ~conflict & (labels[queries] == labels[c:])
        result[f"{kind}_matching_queries"] = int(match.sum())
        result[f"{kind}_conflicting_support"] = int((match & conflict).sum())
        result[f"{kind}_unanimous_correct"] = int(correct.sum())
        result[f"{kind}_views_with_matches"] = int(match.any())
    return result


def inspect_window(net, view, targets):
    if view.context_count != 768 or view.row_count != 1024 or net.packing.category_capacity != 32:
        raise ValueError("unexpected training window or model configuration")
    packed = pack(view, net.packing, torch.device("cpu"))
    values = net._values(packed).numpy()
    if not np.isfinite(values).all() or np.max(np.abs(values)) > 10:
        raise ValueError("nonfinite or unbounded model input")
    return Counter(
        views=1,
        columns=len(view.features),
        queries=len(targets),
        constant_columns=int(np.sum(np.ptp(values[:768], axis=0) == 0)),
        clipped_numeric_context=int((packed.numeric[:768].abs() > 10).sum()),
        clipped_numeric_query=int((packed.numeric[768:].abs() > 10).sum()),
        **level_counts(view, packed, values),
        **label_counts(view, targets, packed),
        **row_overlap(view, targets, values),
    )


def check_totals(actual, groups, expected):
    by_task = Counter({k: groups[k]["views"] for k in TASKS})
    if (
        actual["views"] != 4 * expected["tables"]
        or actual["queries"] != expected["query_targets"]
        or actual["columns"] != 4 * expected["features"]
        or actual["category_columns"] != 4 * expected["categorical_features"]
        or actual["typed_views"] != 4 * expected["categorical_tables"]
        or actual["above_32"] != expected["columns_above_32"]
        or actual["minority_below_20pct"] != expected.get("below_20pct", 0)
        or any(by_task[k] != expected.get(k + "_views", 0) for k in TASKS)
        or actual["constant_categories"] != actual["zero_range_categories"]
        or actual["raw_matching_queries"] + actual["new_matching_queries"]
        != actual["encoded_matching_queries"]
    ):
        raise ValueError("different learner inputs from the published graph draw")


@cache
def local_encoder():
    return encoder()


def inspect_source(item):
    root, row = item
    full, labels = tabicl_train.sample(root, row, 3072, 1024)
    return [
        (view.task_type, inspect_window(local_encoder(), view, targets))
        for view, targets in training_windows.views(full, labels, range(4))
    ]


def intake(root, published, workers=1):
    if published:
        receipt, rows = publication(root)
        key = receipt["index_sha256"]
    else:
        receipt = read(root.with_suffix(".json"))
        key = sha((root / "selection.jsonl").read_bytes())
        header, reasons, records = stream(root)
        if (
            key != receipt["selection_sha256"]
            or header != receipt["header"]
            or reasons != receipt["outcomes"]
        ):
            raise ValueError("changed generator audit")
        rows = [r for r, _ in records]
    if receipt["split"] != "synthetic training" or receipt["diagnostic_only"] is not True:
        raise ValueError("expected an offline synthetic draw")
    total = Counter()
    groups = {k: Counter() for k in TASKS}
    sources = ordered(inspect_source, ((root, row) for row in rows), workers)
    for i, results in enumerate(sources, 1):
        for task, stats in results:
            total.update(stats)
            groups[task].update(stats)
        if i % 128 == 0 or i == len(rows):
            print(f"packed={i}/{len(rows)} views={total['views']}", flush=True)
    check_totals(total, groups, receipt["accepted"])
    return dict(
        diagnostic_only=True,
        split="synthetic training",
        source_sha256=key,
        source_file="index.json" if published else "selection.jsonl",
        counts=total,
        tasks=groups,
    )


if __name__ == "__main__":
    sys.addaudithook(no_network)
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--published", action="store_true")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    save(args.out, intake(args.root, args.published, args.workers))
