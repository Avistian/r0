"""Generate nominal observations of synthetic features for a paired training ablation."""

import numpy as np

from r0.modules.episodes import CompactPredictorView, Feature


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


def observe(view, position):
    """One draw per training slot, independent of source contents and labels."""
    rng = np.random.default_rng([36703, position])
    if rng.random() >= 2 / 3:
        return view
    features = list(view.features)
    candidates = [i for i, f in enumerate(features) if f.kind == "continuous"]
    if len(candidates) < 2:
        return view
    count = min(len(candidates) - 1, max(1, round(len(candidates) * rng.uniform(0.15, 0.75))))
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
