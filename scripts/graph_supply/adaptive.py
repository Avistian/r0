"""Support-only evidence for bounded adaptive draws from the same generator slot."""

import math

import numpy as np

from . import forest


def _loss(truth, predicted):
    return float(np.mean(np.sum(np.square(truth - predicted), axis=1)))


def _tree(x, y, train):
    # The dense routing backend assigns unit mass only to the prefix. Also mask
    # every held-out label at the native boundary, including classification.
    targets = y.astype(np.float32)
    targets[train:] = targets[0]
    return forest._predict(x, targets, train)[train:].astype(np.float64)


def skill(loss, base):
    if not math.isfinite(loss + base) or min(loss, base) < 0:
        raise ValueError("invalid curriculum score")
    return (base - loss) / (base + loss) if base > 0 else -1.0


def describe(example, row):
    """Probe the prepared support only. Ignore all queries and the training loss."""
    k = row["classes"]
    y = example.support[:384]
    x = example.values[: len(y)]
    n = 2 * len(y) // 3
    if n < 32 or not np.isfinite(y).all() or not np.isfinite(x).all():
        raise ValueError("invalid curriculum context")
    truth = np.eye(k)[y] if k else y.astype(np.float64)[:, None]
    prior = truth[:n].mean(axis=0)
    base = _loss(truth[n:], prior)
    varied = np.unique(y[:n]).size > 1
    tree = _tree(x, truth, n) if varied else None
    gain = skill(_loss(truth[n:], tree), base) if varied else -1.0
    # Cheap shape-independent descriptors of the labeled prefix. A dominant
    # column and many weak correlations present different learning problems.
    z = x[:n].astype(np.float64)
    z -= z.mean(axis=0)
    labels = truth[:n] - prior
    scale = np.linalg.norm(z, axis=0) * np.linalg.norm(labels)
    r = np.linalg.norm(z.T @ labels, axis=1) / np.maximum(scale, 1e-20)
    width = row["width"]
    return (
        gain,
        float(r.max()),
        float(np.linalg.norm(r)),
        row["categories"] / width,
        row["active"] / width,
        float(prior.min()) if k else float(np.max(np.abs(labels))),
        float(row.get("missing", False)),
        math.log2(width),
        math.log2(len(y)),
        k,
        int(row["group"] == "typed"),
        int(row["group"] == "history"),
        int(row["group"] == "nine-wide"),
    )


VERSION = "synthetic-support-gap-45m-v1"
ALLOCATION = "synthetic-priority-ten-v1"
DIMENSIONS = 13
TREES = 16
DEPTH = 3
MIN_SKILL = 0.05
MAX_SKILL = 0.85
CAP = 0.25


def head(classes):
    return {0: 0, 2: 1}.get(classes, 2)


def _tree_value(node, vector):
    while isinstance(node, list):
        index, cutoff, left, right = node
        node = left if vector[index] <= cutoff else right
    return node


def estimate(trees, vector):
    return sum(_tree_value(t, vector) for t in trees) / len(trees)


def priority(models, vector):
    if len(vector) != DIMENSIONS or not all(math.isfinite(x) for x in vector):
        raise ValueError("invalid curriculum descriptor")
    model = models[head(vector[9])]
    return (
        MIN_SKILL <= vector[0] <= MAX_SKILL
        and estimate(model["trees"], vector) >= model["threshold"]
    )


def _valid_tree(node, depth=0):
    if type(node) is float:
        return 0 <= node <= CAP
    return (
        depth < DEPTH
        and type(node) is list
        and len(node) == 4
        and type(node[0]) is int
        and 0 <= node[0] < DIMENSIONS
        and type(node[1]) is float
        and math.isfinite(node[1])
        and all(_valid_tree(child, depth + 1) for child in node[2:])
    )


def _valid(model):
    return (
        type(model) is dict
        and model.keys() == {"trees", "threshold"}
        and type(model["threshold"]) is float
        and 0 < model["threshold"] <= CAP
        and type(model["trees"]) is list
        and len(model["trees"]) == TREES
        and all(_valid_tree(tree) for tree in model["trees"])
    )


def _digest(value):
    import hashlib
    import json

    return hashlib.sha256(json.dumps(value, allow_nan=False, sort_keys=True).encode()).hexdigest()


def require(packet, spec):
    from pretrain import plan

    fields = {"version", "models", "stage", "first", "tables", "through", "checkpoint", "evidence"}
    if type(spec) is dict and "pressure" in spec:
        fields.add("pressure")
    if type(spec) is dict and "allocation" in spec:
        fields.add("allocation")
        budget = spec["allocation"]
        if (
            type(budget) is not dict
            or budget.keys() != {"version", "per_200", "first", "evidence", "extra"}
            or budget["version"] != ALLOCATION
            or type(budget["per_200"]) is not int
            or budget["per_200"] != 20
            or type(budget["first"]) is not int
            or budget["first"] < 10_810_000
            or budget["first"] != packet["first"]
            or budget["extra"] not in ("rare-capped", "ordinary")
            or type(budget["evidence"]) is not str
            or len(budget["evidence"]) != 64
            or set(budget["evidence"]) - set("0123456789abcdef")
        ):
            raise ValueError("invalid nomination allocation")
    if (
        not plan.metered(packet)
        or type(spec) is not dict
        or spec.keys() != fields | {"sha256"}
        or spec["version"] != VERSION
        or any(packet[k] != spec[k] for k in ("first", "stage", "tables"))
        or spec["stage"] not in ("A", "B", "C")
        or type(spec["first"]) is not int
        or type(spec["tables"]) is not int
        or spec["tables"] < 200
        or spec["first"] + spec["tables"] > 45_000_000
        or type(spec["through"]) is not int
        or not 0 < spec["through"] <= spec["first"] <= spec["through"] + 1_080_000
        or type(spec["models"]) is not list
        or len(spec["models"]) != 3
        or not all(_valid(m) for m in spec["models"])
        or any(
            type(s) is not str or len(s) != 64 or set(s) - set("0123456789abcdef")
            for s in (spec["checkpoint"], spec["evidence"])
        )
        or spec["sha256"] != _digest({k: spec[k] for k in fields})
    ):
        raise ValueError("invalid synthetic curriculum policy")
    if "pressure" in fields:
        from . import pressure

        pressure.validate(spec)
    return spec["models"]


def policy(packet, models, through, checkpoint, evidence):
    spec = dict(
        version=VERSION,
        models=models,
        stage=packet["stage"],
        first=packet["first"],
        tables=packet["tables"],
        through=through,
        checkpoint=checkpoint,
        evidence=evidence,
    )
    spec["sha256"] = _digest(spec)
    require(packet, spec)
    return spec
