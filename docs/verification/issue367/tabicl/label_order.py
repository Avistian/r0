"""Audit label order on the original multiclass support, before seeing any query outcomes."""

import argparse
import sys
from collections import Counter
from pathlib import Path
from statistics import fmean

import numpy as np
import torch
from context_study import read
from encoding_study import save
from graph_pool import published
from graph_profile import earlier
from mixture367 import mixture_schedule, tabicl_train, training_windows, typed_schedule
from official_reference import no_network

from r0.modules.model.lib.preprocessing import pack_targets

DOC = Path(__file__).parent


def adjacency(centers):
    """For K centers, the sum of all unordered squared distances is K times the scatter."""
    if centers.ndim != 2 or len(centers) < 3 or not np.isfinite(centers).all():
        raise ValueError("expected finite multiclass summaries")
    if np.all(centers == centers[0]):
        return None
    scatter = np.square(centers - centers.mean(axis=0)).sum()
    return float(1 - np.square(np.diff(centers, axis=0)).sum() / (2 * scatter))


def centers(x, indices, counts, categorical):
    _, codes, sizes = np.unique(x, return_inverse=True, return_counts=True)
    if categorical:
        n = len(sizes)
        hist = np.bincount(indices * n + codes, minlength=len(counts) * n)
        return hist.reshape(len(counts), n) / counts[:, None]
    # Twice the midrank, with the first observation numbered one.
    ranks = (2 * sizes.cumsum() + 1 - sizes)[codes]
    return (np.bincount(indices, weights=ranks) / counts)[:, None]


def measure(view, seed):
    n = view.context_count
    k = len(view.classes)
    if (
        view.task_type != "multiclass"
        or k < 3
        or len(set(view.classes)) != k
        or len(view.context_targets) != n
        or set(view.context_targets) != set(view.classes)
    ):
        raise ValueError("incomplete multiclass coverage")
    codes = {c: i for i, c in enumerate(view.classes)}
    indices = np.fromiter((codes[c] for c in view.context_targets), np.int64, count=n)
    counts = np.bincount(indices)
    order = np.random.default_rng([36774, seed]).permutation(k)
    observed = []
    permuted = []
    missing = constant = 0
    for j, f in enumerate(view.features):
        tags = view.tags[:n, j]
        if np.any(tags == 0):
            missing += 1
            continue
        x = view.values[:n, j]
        if np.any(tags != (3 if f.kind == "categorical" else 1)) or not np.isfinite(x).all():
            raise ValueError("invalid input coding")
        means = centers(x, indices, counts, f.kind == "categorical")
        value = adjacency(means)
        if value is None:
            constant += 1
            continue
        observed.append(value)
        permuted.append(adjacency(means[order]))
    return dict(
        classes=k,
        included=len(observed),
        missing=missing,
        constant=constant,
        observed=fmean(observed) if observed else None,
        permuted=fmean(permuted) if permuted else None,
        frequencies=adjacency(counts[:, None]),
        shuffled_counts=adjacency(counts[order, None]),
    )


def aggregate(records, field):
    alternate = {"observed": "permuted", "frequencies": "shuffled_counts"}[field]
    pairs = [r for r in records if r[field] is not None]
    if not pairs:
        raise ValueError("no usable tables")
    rng = np.random.default_rng(36773)
    samples = np.zeros(10000)
    stats = {}
    for k in sorted({r["classes"] for r in pairs}):
        rows = [r for r in pairs if r["classes"] == k]
        values = np.asarray([r[field] for r in rows])
        # Bound bootstrap allocations on the larger original training schedules.
        for start in range(0, len(samples), 500):
            block = samples[start : start + 500]
            ids = rng.integers(len(rows), size=(len(block), len(rows)))
            block += values[ids].sum(1) / len(pairs)
        stats[str(k)] = dict(
            tables=len(rows),
            original=float(values.mean()),
            permuted=fmean(r[alternate] for r in rows),
        )
    point = fmean(r[field] for r in pairs)
    lo, hi = np.quantile(samples, (0.025, 0.975)).tolist()
    return dict(
        omitted=len(records) - len(pairs),
        original=point,
        permuted=fmean(r[alternate] for r in pairs),
        interval=[lo, hi],
        by_size=stats,
        flagged=abs(point) >= 0.05 and (lo > 0 or hi < 0),
    )


def population(root, pool, source):
    if source == "pilot":
        path = root / "graph-extended-1"
        records, key = earlier(path)
        return path, [r for r, _ in records], key, 128
    if source == "fresh":
        path = root / "typed-10000"
        receipt, records = published(path)
        return path, records, receipt["index_sha256"], 3333
    label = f"paper-v2-10000-{source}"
    first = root.parent / label
    if (first / "interrupted").is_dir():
        first /= "interrupted"
    plan = read(first / "schedule.json")
    spec = read(first / "audit.json")["spec"]
    prior = read(DOC / f"{label}-windows.json")
    key = mixture_schedule.digest(plan)
    if key != prior["schedule_sha256"] or spec["seed"] != prior["seed"] or pool is None:
        raise ValueError("different source schedule")
    rows = training_windows.sources(plan["training"], spec)
    return pool, rows, key, prior["coverage"]["multiclass"] // 4


def gap(view, targets, *, legacy):
    """Some original declared vocabularies include empty classes. Never infer their centers."""
    seen = set(view.context_targets)
    declared = set(view.classes)
    if not seen <= declared or not set(targets) <= declared:
        raise ValueError("classification outside the vocabulary")
    if seen == declared:
        return None
    if not legacy:
        raise ValueError("incomplete class coverage in new graph")
    unseen = sum(t not in seen for t in targets)
    return dict(
        tables=1,
        classes_absent=len(declared - seen),
        only_two_present=int(len(seen) == 2),
        tables_with_unobserved_targets=int(unseen > 0),
        unobserved_targets=unseen,
    )


def schedules(rows, key):
    """Reconstruct every pass for both seeds, then match the presentation per physical slot."""
    first = None
    for seed in (36701, 36702):
        spec = dict(context=768, queries=256, batch=4, steps=10000, seed=seed)
        plan = typed_schedule.training(rows, key, seed)
        mapping = {row["slot"]: row for row in training_windows.sources(plan, spec)}
        if (
            len(mapping) != 10000
            or (first is not None and first != mapping)
            or any(
                ("class_order" in row) != (row["task_type"] != "regression")
                for row in mapping.values()
            )
        ):
            raise ValueError("unmatched physical class order")
        first = mapping
    return first


def verify_labels(original, targets, presented, answers, slot):
    """Rebuild the inverse map and check every context index and query answer."""
    k = len(original.classes)
    inverse = np.argsort(np.random.default_rng([36775, slot]).permutation(k))
    expected = {label: int(inverse[j]) for j, label in enumerate(original.classes)}
    if (
        len(expected) != k
        or presented.row_ids != original.row_ids
        or presented.features != original.features
        or presented.strings != original.strings
        or not np.array_equal(presented.values, original.values)
        or not np.array_equal(presented.tags, original.tags)
        or presented.context_targets != original.context_targets
        or targets != answers
        or tuple(sorted(expected, key=expected.get)) != presented.classes
        or gap(presented, answers, legacy=False)
    ):
        raise ValueError("wrong class assignment or changed data")
    packed = pack_targets(presented, torch.device("cpu"))[0].tolist()
    if packed != [expected[t] for t in original.context_targets] or [
        presented.classes.index(t) for t in answers
    ] != [expected[t] for t in targets]:
        raise ValueError("incorrect class assignment in the model inputs")
    return dict(
        tables=1,
        moved=int(presented.classes != original.classes),
        context=len(packed),
        queries=len(answers),
        first_context=packed.count(0),
        first_query=answers.count(presented.classes[0]),
    )


def study(root, pool, source):
    path, rows, key, expected = population(root, pool, source)
    records = []
    seen = set()
    columns = Counter()
    absent = Counter()
    arms = Counter()
    scheduled = schedules(rows, key) if source == "fresh" else None
    assigned = []
    checked = {k: Counter() for k in ("binary", "multiclass")}
    for i, r in enumerate(rows, 1):
        if r["identity"] in seen:
            raise ValueError("duplicate table")
        seen.add(r["identity"])
        if r["task_type"] == "multiclass" or (scheduled and r["task_type"] == "binary"):
            view, y = tabicl_train.sample(path, r, 3072, 1024)
            if scheduled:
                slot = r["slot"]
                revised, answers = tabicl_train.sample(path, scheduled[slot], 3072, 1024)
                checked[view.task_type].update(verify_labels(view, y, revised, answers, slot))
                if view.task_type == "multiclass":
                    assigned.append(measure(revised, int(r["sha256"][:16], 16)))
            if view.task_type == "multiclass":
                gaps = gap(view, y, legacy=source in ("a", "b"))
                if gaps:
                    absent.update(gaps)
                    arms.update([r["arm"]])
                    continue
                # Seed by accepted payload, never the position of a table within a schedule.
                row = measure(view, int(r["sha256"][:16], 16))
                records.append(row)
                columns.update({k: row[k] for k in ("included", "constant", "missing")})
        if i % 500 == 0 or i == len(rows):
            print(f"tables={i}/{len(rows)} multiclass={len(records)}", flush=True)
    if len(records) + absent["tables"] != expected or len(rows) != (
        384 if source == "pilot" else 10000
    ):
        raise ValueError("incomplete multiclass input coverage")
    results = dict(
        diagnostic_only=True,
        split="synthetic training",
        source=source,
        source_sha256=key,
        tables=len(records),
        incomplete=absent,
        incomplete_by_source=arms,
        columns=columns,
        features=aggregate(records, "observed"),
        frequencies=aggregate(records, "frequencies"),
    )
    if scheduled:
        if len(assigned) != 3333 or checked["binary"]["tables"] != 3334:
            raise ValueError("incomplete assigned class check")
        results["scheduled"] = dict(
            order_sha256=mixture_schedule.digest([scheduled[k] for k in sorted(scheduled)]),
            labels=checked,
            features=aggregate(assigned, "observed"),
            frequencies=aggregate(assigned, "frequencies"),
        )
    return results


if __name__ == "__main__":
    sys.addaudithook(no_network)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--pool", type=Path)
    parser.add_argument("--source", choices=("a", "b", "pilot", "fresh"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    save(args.out, study(args.root, args.pool, args.source))
