"""Export just the first four synthetic training tables with all four disjoint views."""

import argparse
import hashlib
import json
import re
from dataclasses import asdict
from pathlib import Path

import course_rows
import course_stream

SEED = 36701
HERE = Path(__file__).resolve().parent


def cells(tags, values, strings):
    result = []
    for tag, value in zip(tags, values, strict=True):
        if tag == 0:
            result.append(None)
        elif tag == 1:
            result.append(float(value))
        elif tag == 2:
            result.append(int(strings[int(value)]))
        elif tag == 3:
            result.append(strings[int(value)])
        else:
            raise ValueError("unexpected cell tag")
    return result


def render(view, targets):
    values = [
        dict(id=row, values=cells(tags, data, view.strings))
        for row, tags, data in zip(
            view.row_ids, view.tags.tolist(), view.values.tolist(), strict=True
        )
    ]
    n = view.context_count
    inputs = dict(
        task_type=view.task_type,
        features=[asdict(f) for f in view.features],
        context=values[:n],
        context_targets=view.context_targets,
        queries=values[n:],
        classes=view.classes,
        class_provenance=view.class_provenance,
    )
    answers = dict(query_ids=view.query_ids, query_targets=targets)
    return inputs, answers


def addresses(order):
    size = len(order[0])
    return [[k * size + ids.index(i) for k, ids in enumerate(order)] for i in range(4)]


def source(row):
    arm = row.get("arm", "selected")
    if (
        arm not in {"native", "history", "nine-wide", "equal-weight", "selected"}
        or ("arm" in row and arm == "selected")
        or not re.fullmatch("[a-f0-9]{64}", row["identity"])
    ):
        raise ValueError("unexpected synthetic source")
    return arm


def save(path, data):
    raw = json.dumps(data, ensure_ascii=True, separators=(",", ":"), allow_nan=False)
    with path.open("x", encoding="ascii") as f:
        f.write(raw + "\n")


def extract(pool, output, records, spec, indices, table):
    from mixture367 import nominal, tabicl_train

    initial = records[indices[0]]
    arm = source(initial)
    for window, index in enumerate(indices):
        row = records[index]
        if row != dict(initial, window=window):
            raise ValueError("repeated view does not refer to the same table")
        view, labels = tabicl_train.sample(pool, row, 768, 256)
        view, labels = nominal.training_view(view, labels, index, spec)
        public, key = render(view, labels)
        prefix = output / f"table-{table}-window-{window}"
        save(prefix.with_suffix(".json"), public)
        save(prefix.with_suffix(".answers.json"), key)
    observed = course_rows.inspect(course_rows.load(output, table))
    return dict(
        identity=initial["identity"],
        sha256=initial["sha256"],
        pool=arm,
        updates=[k // 4 + 1 for k in indices],
        positions=[k % 4 + 1 for k in indices],
        observed=observed,
    )


def build(records, digest, pool, output):
    raw = (records / "recipe.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError("different recipe receipt")
    receipt = json.loads(raw)
    expected = receipt["seeds"][str(SEED)]
    spec = expected["spec"]
    saved = course_rows.read(records / f"{SEED}.json")
    rows = course_stream.check(saved, expected)
    if (
        receipt["diagnostic_only"] is not True
        or spec["seed"] != SEED
        or (spec["steps"], spec["batch"], spec["context"], spec["queries"]) != (10000, 4, 768, 256)
    ):
        raise ValueError("expected the first seed of the paired study")
    output.mkdir()
    tables = []
    for table, indices in enumerate(addresses(saved["order"]), 1):
        info = extract(pool, output, rows, spec, indices, table)
        if info["observed"]["task"] != saved["effective"][table - 1]:
            raise ValueError("different effective task")
        tables.append(info)
    save(
        output / "batch.json",
        dict(
            seed=SEED,
            recipe=receipt["recipe"],
            name=receipt["name"],
            training_only=True,
            receipt_sha256=digest,
            training_sha256=expected["training_sha256"],
            tables=tables,
        ),
    )
    for name in ("course_rows.py", "batch-exercise.md"):
        target = output / ("README.md" if name.endswith(".md") else name)
        target.write_bytes((HERE / name).read_bytes())
    with (output / "SHA256SUMS").open("x", encoding="ascii") as f:
        for path in sorted(output.iterdir()):
            if path.name != "SHA256SUMS":
                print(hashlib.sha256(path.read_bytes()).hexdigest(), path.name, sep="  ", file=f)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--records", type=Path, required=True)
    ap.add_argument("--receipt-sha256", required=True)
    ap.add_argument("--pool", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    build(args.records, args.receipt_sha256, args.pool, args.out)
