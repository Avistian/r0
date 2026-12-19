"""Inspect the training records used for a paired architecture comparison, offline."""

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

KEYS = ("identity", "source_sha256", "sha256")


def digest(value):
    canonical = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(canonical.encode()).hexdigest()


def batch(rows, step):
    if type(step) is not int or step < 1 or 4 * step > len(rows):
        raise ValueError("update is outside the training schedule")
    return rows[4 * (step - 1) : 4 * step]


def restore(record):
    tables, order = record["tables"], record["order"]
    if not tables or len(order) != 4 or any("window" in t for t in tables):
        raise ValueError("invalid training tables or pass count")
    for key in KEYS:
        values = [t.get(key) for t in tables]
        if any(not isinstance(x, str) or not re.fullmatch("[a-f0-9]{64}", x) for x in values):
            raise ValueError(f"invalid training {key}")
        if len(set(values)) != len(tables):
            raise ValueError(f"expected distinct training {key} values")
    expected = list(range(len(tables)))
    for i, ids in enumerate(order):
        if (
            any(type(n) is not int for n in ids)
            or sorted(ids) != expected
            or (i == 0 and ids != expected)
        ):
            raise ValueError("invalid permutation of training tables")
    return [dict(tables[idx], window=w) for w, ids in enumerate(order) for idx in ids]


def compact(rows):
    n, remainder = divmod(len(rows), 4)
    if n < 1 or remainder:
        raise ValueError("incomplete training schedule")
    tables = [{k: v for k, v in t.items() if k != "window"} for t in rows[:n]]
    position = {t["identity"]: i for i, t in enumerate(tables)}
    order = [
        [position.get(row["identity"], -1) for row in rows[i : i + n]]
        for i in range(0, len(rows), n)
    ]
    record = dict(tables=tables, order=order)
    if digest(restore(record)) != digest(rows):
        raise ValueError("changed training table, class order or window number")
    return record


def extract(plan, expected):
    if digest(plan) != expected:
        raise ValueError("incorrect source schedule digest")
    return compact(plan["training"])


def exposure(tables, effective):
    """Some original multiclass sources retained exactly two context labels."""
    if len(tables) != len(effective) or any(
        kind not in ("binary", "multiclass", "regression")
        or (kind != table["task_type"] and (table["task_type"], kind) != ("multiclass", "binary"))
        for table, kind in zip(tables, effective, strict=True)
    ):
        raise ValueError("inconsistent effective task for training table")
    return {k: 4 * n for k, n in Counter(effective).items()}


def check(record, expected):
    if digest(record) != expected["record_sha256"]:
        raise ValueError("training address digest changed")
    rows = restore(record)
    if len(rows) != 40000 or digest(rows) != expected["training_sha256"]:
        raise ValueError("training sequence changed")
    order = hashlib.sha256(json.dumps([r["identity"] for r in rows]).encode()).hexdigest()
    if order != expected["training_order"]:
        raise ValueError("different order from training audit")
    tasks = exposure(record["tables"], record["effective"])
    if tasks != expected["views"] or set(tasks) != {"binary", "multiclass", "regression"}:
        raise ValueError("different task composition")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=[36701, 36702], default=36701)
    parser.add_argument("--update", type=int, default=1)
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    receipt = json.loads((root / "recipe.json").read_bytes())
    key = str(args.seed)
    record = json.loads((root / f"{key}.json").read_bytes())
    rows = check(record, receipt["seeds"][key])
    effective = [record["effective"][i] for order in record["order"] for i in order]
    data = dict(
        recipe=receipt["recipe"],
        seed=args.seed,
        step=args.update,
        training=batch(rows, args.update),
        effective=batch(effective, args.update),
    )
    print(json.dumps(data, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
