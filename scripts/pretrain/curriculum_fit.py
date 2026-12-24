"""Learn bounded risk estimates offline. Export plain numbers, never fitted Python objects."""

import numpy as np
from graph_supply import adaptive


def _export(tree, i=0):
    left, right = tree.children_left[i], tree.children_right[i]
    if left == right:
        return float(np.clip(tree.value[i, 0, 0], 0, adaptive.CAP))
    return [
        int(tree.feature[i]),
        float(tree.threshold[i]),
        _export(tree, left),
        _export(tree, right),
    ]


def reward(teacher, student):
    """Suppress both easy ties and noisy examples where neither predictor helps."""
    return np.minimum(np.maximum(teacher - student - 0.01, 0), adaptive.CAP) * np.clip(
        (teacher - adaptive.MIN_SKILL) / 0.10, 0, 1
    )


def _fit(x, y):
    from sklearn.ensemble import ExtraTreesRegressor

    keep = x[:, 0] >= adaptive.MIN_SKILL
    if len(y) < 256 or keep.sum() < 128 or np.count_nonzero(y[keep] > 0) < 8:
        raise ValueError("insufficient learnable challenges")
    ensemble = ExtraTreesRegressor(
        n_estimators=adaptive.TREES,
        random_state=45023,
        max_depth=adaptive.DEPTH,
        min_samples_leaf=max(32, int(keep.sum() // 16)),
        max_features=0.75,
        n_jobs=1,
    ).fit(x[keep], y[keep])
    trees = [_export(t.tree_) for t in ensemble.estimators_]
    # Do not reward nearly solved tasks just because a small positive gap
    # remains. Aim at 38% of the original pool, before the bounded redraws.
    scores = [
        adaptive.estimate(trees, vector) for vector in x[keep] if vector[0] <= adaptive.MAX_SKILL
    ]
    if len(scores) < 64:
        raise ValueError("insufficient nonsaturated challenges")
    quantile = max(0, 1 - 0.38 * len(y) / len(scores))
    return dict(trees=trees, threshold=float(np.quantile(scores, quantile)))


def fit(rows):
    x = np.asarray([r["descriptors"] for r in rows], dtype=np.float64)
    metrics = np.asarray([[r["teacher"], r["student"]] for r in rows], dtype=np.float64)
    if (
        x.shape != (len(rows), adaptive.DIMENSIONS)
        or not np.isfinite(x).all()
        or not np.isfinite(metrics).all()
        or (np.abs(metrics) > 1).any()
    ):
        raise ValueError("invalid synthetic measurements")
    y = reward(*metrics.T)
    kinds = np.array([adaptive.head(k) for k in x[:, 9]])
    return [_fit(x[kinds == j], y[kinds == j]) for j in range(3)]


def _summary(pairs, key):
    teacher, student = np.asarray([[row[key]["teacher"], row[key]["student"]] for row in pairs]).T
    values = reward(teacher, student)
    if not np.isfinite(values).all() or not (np.abs([teacher, student]) <= 1).all():
        raise ValueError("invalid matched score")
    return values, dict(
        teacher=float(teacher.mean()),
        student=float(student.mean()),
        positive_gap=float(values.mean()),
        witness_rate=float(((teacher > 0.1) & (teacher > student + 0.05)).mean()),
        signal_rate=float((teacher >= adaptive.MIN_SKILL).mean()),
        solved_rate=float((student > 0.90).mean()),
    )


def compare(results):
    """Paired differences by slot. Include unchanged and backstop draws."""
    pairs = [row for row in results if row["outcome"] != "exhausted"]
    if not pairs or any(row["outcome"] not in ("priority", "limit") for row in pairs):
        raise ValueError("missing matched results")
    m = len(pairs)
    count = sum(row["outcome"] == "priority" for row in pairs)
    original, a = _summary(pairs, "control")
    selected, b = _summary(pairs, "selected")
    gain = selected - original
    rng = np.random.default_rng(4519)
    samples = np.concatenate([rng.choice(gain, (32, m)).mean(axis=1) for _ in range(128)])
    low, high = np.quantile(samples, (0.025, 0.975))
    return dict(
        matches=m,
        exhausted=len(results) - m,
        priority=count,
        limit=m - count,
        control=a,
        selected=b,
        gap_gain=float(gain.mean()),
        gap_gain_low=float(low),
        gap_gain_high=float(high),
    )
