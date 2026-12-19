"""Use all S1 rows once with disjoint context and query partitions."""

import numpy as np

from r0.modules.episodes import CompactPredictorView

COUNT = 4
CONTEXT = 768
QUERIES = 256


def steps_per_pass(spec):
    if (
        spec["context"] != CONTEXT
        or spec["queries"] != QUERIES
        or spec.get("context_stage")
        or spec["steps"] < COUNT
        or spec["steps"] % COUNT
    ):
        raise ValueError("four windows require 768+256 rows and four equal training passes")
    return spec["steps"] // COUNT


def partition(labels, classes):
    """Stratify only the 3,072 labeled rows. Query contents cannot affect membership."""
    if len(labels) != COUNT * CONTEXT:
        raise ValueError("wrong source size for training windows")
    order = np.random.default_rng(36724).permutation(len(labels))
    if classes:
        # A random order within each class, then deal one row to each of four supports.
        _, indices, counts = np.unique(labels, return_inverse=True, return_counts=True)
        if counts.min() < COUNT:
            raise ValueError("insufficient class support for disjoint training windows")
        order = order[np.argsort(indices[order], kind="stable")]
    return np.sort(order.reshape(-1, COUNT).T, axis=1)


def inspect(values, tags, strings, labels, classes, screen):
    if np.any(np.abs(values) > np.finfo(np.float32).max):
        return "support_extreme_feature"
    if classes and np.unique(labels, return_counts=True)[1].min() < COUNT:
        return "support_rare_class"
    for ids in partition(labels, classes):
        reason = screen(
            values[ids],
            tags[ids],
            strings,
            [labels[i] for i in ids],
            CONTEXT,
            bool(classes),
            aliases=True,
        )
        if reason:
            return "support_" + reason
    return None


def views(view, targets, windows, *, context_windows=1):
    """Keep the original query stride when joining adjacent labeled partitions."""
    if type(context_windows) is not int or context_windows not in (1, 2, COUNT):
        raise ValueError("unexpected context window count")
    if len(targets) != QUERIES * COUNT or len(view.query_ids) != len(targets):
        raise ValueError("wrong query count for training windows")
    groups = partition(view.context_targets, view.classes)
    for window in windows:
        if type(window) is not int or not 0 <= window < COUNT:
            raise ValueError("invalid training window")
        support = groups[window]
        if context_windows > 1:
            ids = [(window + j) % COUNT for j in range(context_windows)]
            support = np.sort(groups[ids].ravel())
        queries = range(window, len(targets), COUNT)
        rows = [*support, *(view.context_count + q for q in queries)]
        yield (
            CompactPredictorView(
                task_type=view.task_type,
                features=view.features,
                strings=view.strings,
                classes=view.classes,
                class_provenance=view.class_provenance,
                values=view.values[rows],
                tags=view.tags[rows],
                row_ids=tuple(view.row_ids[j] for j in rows),
                context_count=len(support),
                context_targets=tuple(view.context_targets[i] for i in support),
            ),
            tuple(targets[q] for q in queries),
        )


def expand(rows, seed):
    """Shuffle the task order independently on each pass after the first."""
    result = []
    for j in range(COUNT):
        items = [dict(r, window=j) for r in rows]
        if j:
            np.random.default_rng([36725, seed, j]).shuffle(items)
        result.extend(items)
    return result


def sources(rows, spec):
    """Reconstruct every pass and retain exactly one identity per physical table."""
    count = steps_per_pass(spec) * spec["batch"]
    first = [{k: v for k, v in r.items() if k != "window"} for r in rows[:count]]
    if len(first) != count or expand(first, spec.get("data_seed", spec["seed"])) != rows:
        raise ValueError("wrong order or duplicate training window")
    return first


def preflight(rows, pool, spec, sample):
    """Read each archived table only once, then check all four query and context views."""
    positions = {(r["source_sha256"], r["window"]): i for i, r in enumerate(rows)}
    for r in sources(rows, spec):
        x, y = sample(pool, r, COUNT * CONTEXT, COUNT * QUERIES)
        for j, (view, labels) in enumerate(views(x, y, range(COUNT))):
            yield positions[r["source_sha256"], j], view, labels
