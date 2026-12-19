"""Single-view context transformations. The caller only supplies an inference view."""

from dataclasses import replace
from math import fsum

import numpy as np
from scipy.special import ndtri

from r0.modules.episodes import Feature, PredictorView

MODES = ("ranks", "levels", "bins")


def cdf(values, n):
    """Estimate a smoothed midpoint rank on observed context values, including ties."""
    raw = np.asarray([np.nan if x is None else float(x) for x in values])
    source = np.sort(raw[:n][np.isfinite(raw[:n])])
    if len(np.unique(source)) < 16:
        return None
    left = np.searchsorted(source, raw)
    right = np.searchsorted(source, raw, side="right")
    fraction = (left + right + 1.0) / (2 * (len(source) + 1))
    fraction[np.isnan(raw)] = np.nan
    return fraction


def aggregate(values, y):
    """Keep the original attempted leave-one-out transform, including the negative result."""
    # A query may see the labeled rows for its own group only, plus the same global prior.
    n, d = y.shape
    if n < 2 or n > len(values):
        raise ValueError("ambiguous support")
    totals = np.array([fsum(col) for col in y.T])
    groups = {}
    for i, x in enumerate(values[:n]):
        groups.setdefault(x, []).append(i)
    sums = {x: np.array([fsum(col) for col in y[ids].T]) for x, ids in groups.items()}
    zero = np.zeros(d)
    matrix = np.empty((len(values), d), float)
    for i, x in enumerate(values):
        own = y[i] if i < n else zero
        prior = (totals - own) / (n - int(i < n))
        group_sum = sums.get(x, zero) - own
        count = len(groups.get(x, ())) - int(i < n)
        matrix[i, :] = (group_sum + 10.0 * prior) / (count + 10.0)
    if not np.isfinite(matrix).all():
        raise ValueError("nonfinite summary")
    return matrix


def change(view, mode):
    """Use one inference view. Never pass a query target or drop an original feature."""
    if type(view) is not PredictorView or mode not in MODES:
        raise ValueError("expected an inference view and known transformation")
    n = view.context_count
    width = len(view.features)
    if n < 2 or width > 512:
        raise ValueError("unexpected context or feature count")
    rows = view.context + view.queries
    if view.classes:
        y = np.eye(len(view.classes))[[view.classes.index(t) for t in view.context_targets]]
        if len(view.classes) == 2:
            y = y[:, 1:]
    else:
        y = np.asarray(view.context_targets, dtype=float)[:, None]
    features = list(view.features)
    columns = {}
    num_extra = 0
    order = sorted(range(width), key=lambda j: view.features[j].kind != "categorical")
    for j in order:
        kinds = view.features[j].kind
        if mode != "ranks" and len(features) + y.shape[1] > 512:
            break
        if kinds not in ("continuous", "count", "categorical"):
            continue
        values = [r.values[j] for r in rows]
        if kinds == "categorical":
            if mode == "ranks" or len(set(values[:n]) - {None}) < 3:
                continue
            groups = values
        elif mode == "levels":
            continue
        else:
            p = cdf(values, n)
            if p is None:
                continue
            if mode == "ranks":
                features[j] = Feature(features[j].name, "continuous")
                columns[j] = [float(x) if np.isfinite(x) else None for x in ndtri(p)]
                continue
            groups = [int(x * 16) if np.isfinite(x) else None for x in p]
        summary = aggregate(groups, y)
        for k in range(summary.shape[1]):
            columns[len(features)] = summary[:, k].tolist()
            features.append(Feature(f"__r0_group_{j}_{k}", "continuous"))
            num_extra += 1
    if not columns:
        return view
    if len({f.name for f in features}) != len(features):
        raise ValueError("duplicate feature")
    new = []
    for i, r in enumerate(rows):
        v = list(r.values) + [None] * num_extra
        for j, col in columns.items():
            v[j] = col[i]
        new.append(replace(r, values=tuple(v)))
    return replace(view, features=tuple(features), context=tuple(new[:n]), queries=tuple(new[n:]))
