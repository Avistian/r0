"""Count how much two synthetic training schedules actually share. Python 3.11+."""

import argparse
import hashlib
import json
from collections import Counter
from itertools import combinations
from pathlib import Path
from zipfile import ZipFile

import course_stream

NAMES = ("10000", "typed", "blend", "more", "pair", "search")
TASKS = ("binary", "multiclass", "regression")
SEEDS = ("36701", "36702")


def key(table):
    task = table["task_type"]
    order = table.get("class_order", [])
    k = len(order)
    if (
        task not in TASKS
        or type(order) is not list
        or (task == "regression" and k)
        or (task == "binary" and k != 2)
        or (task == "multiclass" and not 3 <= k <= 10)
        or (k and table.get("vocabulary") != "declared")
        or any(type(i) is not int for i in order)
        or sorted(order) != list(range(k))
    ):
        raise ValueError("invalid or absent class order for a corrected task")
    return table["sha256"], task, tuple(order)


def compare(first, second, *, corrected):
    """Compare two complete visits. Position counts refer to the supplied visit."""
    n = len(first)
    if not n or n != len(second) or n % 4:
        raise ValueError("expected equal numbers of four-table batches")
    result = {}
    for attr, name in (("source_sha256", "sources"), ("sha256", "files")):
        x, y = ({t[attr] for t in items} for items in (first, second))
        if len(x) != n or len(y) != n:
            raise ValueError("expected distinct inputs within each visit")
        result[name] = len(x & y)
    if corrected:
        a, b = [key(t) for t in first], [key(t) for t in second]
        common = set(a).intersection(b)
        by_task = Counter(task for _, task, _ in common)
        result.update(
            ordered=len(common),
            ordered_by_task={k: by_task[k] for k in TASKS},
            same_position=sum(i == j for i, j in zip(a, b, strict=True)),
            unchanged_batches=sum(a[i : i + 4] == b[i : i + 4] for i in range(0, n, 4)),
        )
    return result


def read(path):
    """Inspect data members without extracting or executing any archive member."""
    with ZipFile(path) as archive:
        files = archive.namelist()
        if (
            len(set(files)) != len(files)
            or set(files)
            != {
                "SHA256SUMS",
                "recipe.json",
                "README.md",
                "course_stream.py",
                "36701.json",
                "36702.json",
            }
            or any(item.file_size > 6 << 20 for item in archive.infolist())
        ):
            raise ValueError("unexpected training archive")
        data = {n: archive.read(n) for n in files}
    sums = data.pop("SHA256SUMS")
    actual = "".join(f"{hashlib.sha256(data[k]).hexdigest()}  {k}\n" for k in sorted(data))
    if sums != actual.encode():
        raise ValueError("changed training archive")
    receipt = json.loads(data["recipe.json"])
    name = receipt["recipe"]
    if name not in NAMES or set(receipt["seeds"]) != set(SEEDS):
        raise ValueError("expected both seeds of a measured recipe")
    records = {}
    for seed in SEEDS:
        record = json.loads(data[f"{seed}.json"])
        expected = receipt["seeds"][seed]
        spec = expected["spec"]
        if (spec["seed"], spec["steps"], spec["batch"], spec["context"], spec["queries"]) != (
            int(seed),
            10000,
            4,
            768,
            256,
        ) or {"observation", "target_policy"} & spec.keys():
            raise ValueError("unexpected training configuration")
        course_stream.check(record, expected)
        records[seed] = record
    return name, records


def visits(left, right, *, corrected):
    result = compare(left["tables"], right["tables"], corrected=corrected)
    if corrected:
        # The same sequence of task positions is shuffled for every corrected draw.
        if left["order"] != right["order"]:
            raise ValueError("different visit permutations")
        a, b = [key(t) for t in left["tables"]], [key(t) for t in right["tables"]]
        for x, y in zip(a, b, strict=True):
            if x[1:] != y[1:]:
                raise ValueError("task or output permutation changed at a matched slot")
        same = [x == y for x, y in zip(a, b, strict=True)]
        result["unchanged_batches_by_visit"] = [
            sum(all(same[i] for i in order[p : p + 4]) for p in range(0, len(order), 4))
            for order in left["order"]
        ]
    return result


def analyze(paths):
    inputs = {}
    hashes = {}
    for path in paths:
        name, records = read(path)
        if name in inputs:
            raise ValueError("duplicate training condition")
        inputs[name] = records
        hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    if set(inputs) != set(NAMES):
        raise ValueError("expected all six conditions")
    within = {}
    for name in NAMES:
        a, b = (inputs[name][s]["tables"] for s in SEEDS)
        within[name] = compare(a, b, corrected=name != "10000")
        if name != "10000" and (
            within[name]["sources"] != 10000 or within[name]["ordered"] != 10000
        ):
            raise ValueError("expected the same corrected tables for both seeds")
    comparisons = {}
    for seed in SEEDS:
        comparisons[seed] = {
            f"{x}-{y}": visits(inputs[x][seed], inputs[y][seed], corrected="10000" not in (x, y))
            for x, y in combinations(NAMES, 2)
        }
    return dict(
        archive_sha256={k: hashes[k] for k in NAMES},
        between_seeds=within,
        between_recipes=comparisons,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archives", type=Path, nargs="*")
    parser.add_argument("--out", type=Path, required=True)
    opt = parser.parse_args()
    folder = Path(__file__).resolve().parent
    inputs = opt.archives or [
        folder / "training-records.zip",
        *sorted((folder / "other-training-records").glob("*.zip")),
    ]
    report = analyze(inputs)
    with opt.out.open("x") as output:
        output.write(
            json.dumps(report, allow_nan=False, sort_keys=True, separators=(",", ":")) + "\n"
        )
    for seed, pairs in report["between_recipes"].items():
        print(seed, "matched equal vs challenger", pairs["blend-search"])
