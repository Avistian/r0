"""Audit training-only class partitions and exact category encodings on a fixed schedule."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
from context_study import read
from encoding_study import save
from mixture367 import mixture_schedule as schedules
from mixture367 import modal_reference, nominal, tabicl_train
from mixture367.tabicl_reference import coverage

POLICIES = ("2500", "binary", "categorical", "combined")


def check_categories(before, after):
    if (
        before.row_ids != after.row_ids
        or before.strings != after.strings[: len(before.strings)]
        or not np.array_equal(before.tags == 0, after.tags == 0)
    ):
        raise ValueError("the rows or missingness changed")
    if before is after:
        return
    n = before.context_count
    unchanged = []
    for j, (a, b) in enumerate(zip(before.features, after.features, strict=True)):
        if a == b:
            unchanged.append(j)
            continue
        if a.kind != "continuous" or a.name != b.name or b.kind != "categorical":
            raise ValueError("unexpected conversion")
        valid = before.tags[:, j] == 1
        raw = before.values[:, j]
        ids = after.values[:, j]
        x = raw[:n][valid[:n]]
        y = ids[:n][valid[:n]]
        mapping = dict(zip(x, y, strict=True))
        if (
            not 2 <= len(mapping) <= 16
            or len(set(mapping.values())) != len(mapping)
            or not np.all(after.tags[:, j][valid] == 3)
        ):
            raise ValueError("lost an observed context level")
        categories = set(mapping.values())
        for value, code in zip(raw[valid], ids[valid], strict=True):
            if (value in mapping and mapping[value] != code) or (
                value not in mapping and code in categories
            ):
                raise ValueError("incorrect query category mapping")
    if not (
        np.array_equal(before.values[:, unchanged], after.values[:, unchanged])
        and np.array_equal(before.tags[:, unchanged], after.tags[:, unchanged])
    ):
        raise ValueError("changed an unrelated column")


def check_targets(before, targets, after, new_targets):
    if before is after:
        if targets != new_targets:
            raise ValueError("unexpected query reassignment")
        return
    if (
        before.task_type != "multiclass"
        or after.task_type != "binary"
        or after.classes != ("0", "1")
        or set(after.context_targets) != set(after.classes)
        or before.features != after.features
        or before.row_ids != after.row_ids
        or not np.array_equal(before.values, after.values)
        or not np.array_equal(before.tags, after.tags)
    ):
        raise ValueError("invalid binary partition")
    grouped = {}
    for left, right in zip(
        before.context_targets + targets, after.context_targets + new_targets, strict=True
    ):
        if grouped.setdefault(left, right) != right or right not in after.classes:
            raise ValueError("inconsistent labels")


def audit(pool, run, letter):
    base = read(run / "schedule.json")
    if schedules.digest(base) != read(run / "audit.json")["schedule_sha256"]:
        raise ValueError("the reference schedule changed")
    settings = {p: modal_reference.spec(f"v2-{p}-{letter}") for p in POLICIES}
    if settings["2500"] != read(run / "audit.json")["spec"]:
        raise ValueError("wrong seed or schedule")
    counts = {p: Counter() for p in POLICIES}
    converted = Counter()
    for i, rec in enumerate(base["training"]):
        if rec["block"] not in range(86, 94):
            raise ValueError("held-out table")
        view, labels = tabicl_train.sample(pool, rec, base["context"], base["queries"])
        views = {p: nominal.training_view(view, labels, i, s) for p, s in settings.items()}
        binary, y = views["binary"]
        cat, original = views["categorical"]
        combined, z = views["combined"]
        check_categories(view, cat)
        check_targets(view, labels, binary, y)
        if (
            cat.context_targets != view.context_targets
            or original != labels
            or combined.context_targets != binary.context_targets
            or z != y
            or combined.features != cat.features
            or combined.strings != cat.strings
            or not np.array_equal(combined.values, cat.values)
            or not np.array_equal(combined.tags, cat.tags)
        ):
            raise ValueError("the interventions interfere with each other")
        if view is not binary:
            converted[rec["arm"]] += 1
        for p, (x, targets) in views.items():
            if len(targets) != base["queries"] or x.context_count != base["context"]:
                raise ValueError("label budget changed")
            coverage(counts[p], x)
        if not (i + 1) % 500:
            print(
                f"verified={i + 1}/{len(base['training'])} binary={counts['combined']['binary']}"
                f" categorical={counts['combined']['categorical_tables']}",
                flush=True,
            )
    digests = {
        k: schedules.digest(
            dict(base, **{key: s[key] for key in ("observation", "target_policy") if key in s})
        )
        for k, s in settings.items()
    }
    return dict(
        training_order=tabicl_train.training_order(base["training"]),
        schedules=digests,
        seed=settings["2500"]["seed"],
        inputs=counts,
        binary_partitions=converted,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pool", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--letter", choices=("a", "b"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    save(args.out, audit(args.pool, args.run, args.letter))
