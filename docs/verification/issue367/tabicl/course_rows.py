"""Audit four visits to the first synthetic batch and score one saved prediction."""

import argparse
import hashlib
import json
import math
from collections import Counter
from pathlib import Path
from statistics import fmean

INPUT = {
    "task_type",
    "features",
    "classes",
    "class_provenance",
    "context",
    "context_targets",
    "queries",
}


def numeric(x):
    return type(x) in (float, int) and math.isfinite(x)


def validate(view, key, context, queries):
    support, labels = view["context"], view["context_targets"]
    test, answers = view["queries"], key["query_targets"]
    if (
        set(view) != INPUT
        or set(key) != {"query_ids", "query_targets"}
        or key["query_ids"] != [r["id"] for r in test]
        or len(support) != context
        or len(labels) != context
        or len(test) != queries
        or len(answers) != queries
        or any(set(row) != {"id", "values"} for row in support + test)
    ):
        raise ValueError("the query rows must be unlabeled and match the separate answer key")
    classes = view["classes"]
    expected = "regression" if not classes else "binary" if len(classes) == 2 else "multiclass"
    if (
        view["task_type"] != expected
        or len(classes) == 1
        or len(classes) != len(set(classes))
        or (classes and (set(labels) != set(classes) or not set(answers) <= set(classes)))
        or (not classes and not all(map(numeric, labels + answers)))
    ):
        raise ValueError("unexpected task or target")


def inspect(windows, context=768, queries=256):
    if len(windows) != 4:
        raise ValueError("a physical table must supply four windows")
    first = windows[0][0]
    features = first["features"]
    kinds = [f["kind"] in {"categorical", "ordinal"} for f in features]
    used = set()
    missing = unseen = 0
    for view, key in windows:
        validate(view, key, context, queries)
        if any(
            view[k] != first[k] for k in ("task_type", "features", "classes", "class_provenance")
        ):
            raise ValueError("feature or label order changed")
        levels = [set() for f in features]
        for j, row in enumerate(view["context"] + view["queries"]):
            if row["id"] in used:
                raise ValueError("row reused within a table")
            used.add(row["id"])
            novel = False
            for i, (x, category) in enumerate(zip(row["values"], kinds, strict=True)):
                if x is None:
                    missing += 1
                elif category:
                    if not isinstance(x, str):
                        raise ValueError("expected category text")
                    if j < context:
                        levels[i].add(x)
                    elif x not in levels[i]:
                        novel = True
                elif not numeric(x):
                    raise ValueError("expected numeric value")
            unseen += int(novel)
    return dict(
        task=first["task_type"],
        rows=len(used),
        width=len(features),
        categorical=sum(kinds),
        missing_cells=missing,
        queries_with_unseen_levels=unseen,
    )


def score(view, key, output):
    labels = view["context_targets"]
    truth = key["query_targets"]
    validate(view, key, len(labels), len(truth))
    if output["query_ids"] != key["query_ids"] or output.get("classes", []) != view["classes"]:
        raise ValueError("the prediction uses different queries or classes")
    classes = view["classes"]
    if classes:
        counts = Counter(labels)
        prior = [counts[c] / len(labels) for c in classes]

        def brier(probs, answer):
            if not all(numeric(q) and 0 <= q <= 1 for q in probs) or abs(sum(probs) - 1) > 1e-5:
                raise ValueError("invalid probability vector")
            return sum((q - int(c == answer)) ** 2 for q, c in zip(probs, classes, strict=True))

        constant = fmean(brier(prior, y) for y in truth)
        loss = fmean(brier(p, y) for p, y in zip(output["probabilities"], truth, strict=True))
    else:

        def rmse(values):
            if not all(map(numeric, values)):
                raise ValueError("invalid target prediction")
            return math.sqrt(fmean((x - y) ** 2 for x, y in zip(values, truth, strict=True)))

        constant, loss = rmse([fmean(labels)] * len(truth)), rmse(output["predictions"])
    total = constant + loss
    return dict(constant=constant, model=loss, skill=(constant - loss) / total if total else 0)


def read(path):
    return json.loads(path.read_bytes())


def load(root, table):
    files = [root / f"table-{table}-window-{j}" for j in range(4)]
    return [(read(p.with_suffix(".json")), read(p.with_suffix(".answers.json"))) for p in files]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--table", type=int, choices=range(1, 5), default=1)
    parser.add_argument("--window", type=int, choices=range(4), default=0)
    parser.add_argument("--predictions", type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    for line in (root / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split("  ", 1)
        if (
            Path(name).name != name
            or hashlib.sha256((root / name).read_bytes()).hexdigest() != digest
        ):
            raise ValueError("an example file changed")
    batch = read(root / "batch.json")
    print("Synthetic training examples from", batch["recipe"], "seed", batch["seed"])
    for i, meta in enumerate(batch["tables"], 1):
        windows = load(root, i)
        stats = inspect(windows)
        if stats != meta["observed"]:
            raise ValueError("different view statistics")
        print("Table", i, "updates", meta["updates"], stats)
    if args.predictions:
        view, answers = load(root, args.table)[args.window]
        print("In-sample diagnostic", score(view, answers, read(args.predictions)))


if __name__ == "__main__":
    main()
