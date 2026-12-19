"""Generate nominal observations of synthetic features for a paired training ablation."""

import numpy as np

from r0.modules.episodes import CompactPredictorView, Feature

from . import typed_schedule


def categories(column, present, context, rng):
    """Preserve small discrete support or group a richer column by context quantiles."""
    x = column[:context][present[:context]]
    unique = np.unique(x)
    if len(unique) < 2:
        return None
    if len(unique) <= 16:
        # Keep distinct context values distinct. New values share an unseen token.
        rank = np.searchsorted(unique, column)
        code = np.where(unique[rank.clip(max=len(unique) - 1)] == column, rank, len(unique))
        size = len(unique) + 1
    else:
        levels = int(rng.choice((2, 3, 4, 5, 8, 16, 32, 64, 128, 512)))
        # Observation boundaries come from context alone. Drop repeated cuts and
        # the upper endpoint to avoid encoding an all-constant context column.
        edges = np.unique(np.quantile(x, np.arange(1, levels) / levels))
        edges = edges[edges < unique[-1]]
        if not len(edges):
            return None
        code = np.searchsorted(edges, column)
        size = len(edges) + 1
    # Nothing in the visible string order reveals the original value order.
    return rng.permutation(size)[code], size


def observe(view, position, *, discrete=False):
    """One draw per training slot, independent of source contents and labels."""
    rng = np.random.default_rng([36703, position])
    if rng.random() >= 2 / 3:
        return view
    features = list(view.features)
    candidates = [i for i, f in enumerate(features) if f.kind == "continuous"]
    if len(candidates) < 2:
        return view
    limit = len(candidates) - 1
    if discrete:
        # Keep the original value partition of every observed context column.
        # Avoid treating a high fraction of distinct values as repeated support.
        n = view.context_count
        selected = []
        for j in candidates:
            x = view.values[:n, j][view.tags[:n, j] == 1]
            if 2 <= np.unique(x).size <= min(16, len(x) // 4):
                selected.append(j)
        if not selected:
            return view
        candidates = selected
    count = min(limit, max(1, round(len(candidates) * rng.uniform(0.15, 0.75))))
    values, tags = view.values.copy(), view.tags.copy()
    strings = list(view.strings)
    for j in rng.choice(candidates, count, replace=False):
        if (tags[:, j] > 1).any():
            raise ValueError("nominal generation requires floating point synthetic columns")
        present = tags[:, j] == 1
        result = categories(values[:, j], present, view.context_count, rng)
        if result is None:
            continue
        codes, size = result
        values[present, j] = len(strings) + codes[present]
        tags[present, j] = 3
        strings.extend(f"nom{j}-{k}" for k in range(size))
        features[j] = Feature(features[j].name, "categorical")
    return CompactPredictorView(
        view.task_type,
        tuple(features),
        values,
        tags,
        tuple(strings),
        view.row_ids,
        view.context_count,
        view.context_targets,
        view.classes,
        view.class_provenance,
    )


POLICIES = ("nominal-v1", "discrete-v1")


def apply(view: CompactPredictorView, position: int, policy: str) -> CompactPredictorView:
    """Apply exactly one versioned observation to the training slot."""
    if policy == "discrete-v1":
        return observe(view, position, discrete=True)
    if policy == "nominal-v1":
        return observe(view, position)
    raise ValueError(f"unknown synthetic observation {policy}")


def binary_task(view, targets, position):
    """Make a two-class problem from a random partition of synthetic classes."""
    from .context_screen import screen

    if view.task_type != "multiclass":
        return view, targets
    rng = np.random.default_rng([36720, position])
    if rng.random() >= 0.45:
        return view, targets
    observed = set(view.context_targets)
    levels = [c for c in view.classes if c in observed]
    if len(levels) < 3:
        return view, targets
    rng.shuffle(levels)
    cut = int(rng.integers(1, len(levels)))
    mapping = {k: str(int(i >= cut)) for i, k in enumerate(levels)}
    for k in view.classes:
        if k not in mapping:
            mapping[k] = str(int(rng.integers(2)))
    labels = tuple(mapping[v] for v in view.context_targets)
    c = view.context_count
    # Grouping classes can make a previously imperfect feature a perfect copy.
    # Preserve the original multiclass task in that case, without redrawing.
    if screen(view.values[:c], view.tags[:c], view.strings, labels, c, True, aliases=True):
        return view, targets
    return CompactPredictorView(
        "binary",
        view.features,
        view.values,
        view.tags,
        view.strings,
        view.row_ids,
        c,
        labels,
        ("0", "1"),
        "training-class-partition-v1",
    ), tuple(mapping[v] for v in targets)


def graph_codes(view: CompactPredictorView) -> CompactPredictorView:
    """Restore the generator's numeric labels, independently of the compact string order."""
    if not view.strings:
        if any(f.kind == "categorical" for f in view.features):
            raise ValueError("missing graph labels")
        return view
    levels = np.asarray(view.strings, dtype=view.values.dtype)
    if not np.isfinite(levels).all() or not np.array_equal(levels, np.floor(levels)):
        raise ValueError("expected integer graph labels")
    values = view.values.copy()
    tags = view.tags.copy()
    features = list(view.features)
    for i, feature in enumerate(features):
        if feature.kind == "categorical":
            if not np.all(tags[:, i] == 3):
                raise ValueError("expected observed graph categories")
            values[:, i] = levels[values[:, i].astype(np.intp)]
            tags[:, i] = 1
            features[i] = Feature(feature.name, "continuous")
    return CompactPredictorView(
        view.task_type,
        tuple(features),
        values,
        tags,
        (),
        view.row_ids,
        view.context_count,
        view.context_targets,
        view.classes,
        view.class_provenance,
    )


def training_view(view, targets, position, spec):
    """Keep the two interventions independently switchable on the same scheduled table."""
    if spec.get("observation") == typed_schedule.CODES:
        typed_schedule.observation(spec)
        return graph_codes(view), targets
    if "target_policy" in spec:
        if spec["target_policy"] != "binary-v1":
            raise ValueError("unexpected synthetic target policy")
        view, targets = binary_task(view, targets, position)
    if "observation" in spec:
        view = apply(view, position, spec["observation"])
    return view, targets
