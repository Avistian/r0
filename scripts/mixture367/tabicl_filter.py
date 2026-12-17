"""Audit learnable synthetic contexts with an ExtraTrees out-of-bag screen.

Based on Qu et al., TabICLv2, Appendix E. This local diagnostic uses only
the 768 training context rows. The model never sees a tree prediction.
"""

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor

from .context_screen import archive_for, screen

CONTEXT = 768
SEED = 36719


def inputs(values, tags, meta):
    """The same class-preserving support as tabicl_train.sample, without query access."""
    labels = meta["context_targets"]
    keep = set()
    if meta["classes"]:
        keep = {labels.index(k) for k in set(labels)}
    for index in range(CONTEXT):
        if len(keep) == CONTEXT:
            break
        keep.add(index)
    indices = sorted(keep)
    x = values[indices].astype(np.float64)
    seen = tags[indices]
    if not np.isin(seen, (0, 1, 3)).all() or not np.isfinite(x).all():
        raise ValueError("unexpected synthetic feature type")
    for j in np.flatnonzero((seen == 3).any(0)):
        present = seen[:, j] == 3
        names = np.asarray(meta["strings"])[x[present, j].astype(int)]
        # Recode by the vocabulary actually observed in support. Interned IDs can
        # otherwise depend on the ordering of values outside the selected rows.
        x[present, j] = np.unique(names, return_inverse=True)[1]
    # ExtraTrees casts to float32. Divide in the source precision first to
    # preserve the ordering even when a whole column is outside float32 range.
    x[seen == 0] = 0
    limit = np.max(np.abs(x), axis=0)
    x = (x / np.where(limit > 0, limit, 1)).astype(np.float32)
    for j in np.flatnonzero((seen == 0).any(0)):
        present = seen[:, j] != 0
        x[~present, j] = np.median(x[present, j]) if present.any() else 0
    y = np.asarray(labels)[indices]
    if meta["classes"]:
        classes, ids = np.unique(y, return_inverse=True)
        return x, np.eye(len(classes))[ids]
    target = y.astype(np.float64)
    return x, (target / (np.max(np.abs(target)) or 1))[:, None]


def bootstrap_wins(x, y):
    tree = ExtraTreesRegressor(
        n_estimators=25, bootstrap=True, max_depth=6, random_state=SEED, n_jobs=1
    )
    tree.fit(x, y.ravel() if y.shape[1] == 1 else y)
    predictions = np.zeros_like(y)
    votes = np.zeros(len(x), dtype=int)
    for model, training in zip(tree.estimators_, tree.estimators_samples_, strict=True):
        held = np.bincount(training, minlength=len(x)) == 0
        predictions[held] += model.predict(x[held]).reshape(-1, y.shape[1])
        votes[held] += 1
    valid = votes > 0
    if not valid.any():
        raise ValueError("no out-of-bag predictions")
    constant = np.square(y[valid] - y.mean(0)).sum(1)
    loss = np.square(y[valid] - predictions[valid] / votes[valid, None]).sum(1)
    rng = np.random.default_rng(SEED + 1)
    gain = constant - loss
    draws = rng.integers(len(gain), size=(200, len(gain)))
    return int((gain[draws].sum(1) > 0).sum())


def assess(root, row):
    """The screening threshold is at least 190 strict wins in 200 bootstraps."""
    if row["block"] not in range(86, 94):
        raise ValueError("expected a training block")
    with archive_for(root, row) as (archive, meta):
        n = meta["context_count"]
        values, tags = archive["values"][:n], archive["tags"][:n]
        labels = meta["context_targets"]
        reason = screen(
            values, tags, meta["strings"], labels, CONTEXT, bool(meta["classes"]), aliases=True
        )
        if reason:
            return dict(accepted=False, wins=None, reason=reason)
        x, y = inputs(values, tags, meta)
    wins = bootstrap_wins(x, y)
    extreme = np.any(np.abs(values) > np.finfo(np.float32).max, axis=0)
    return dict(
        accepted=wins >= 190,
        wins=wins,
        reason=None if wins >= 190 else "weak_signal",
        extreme_columns=int(extreme.sum()),
    )
