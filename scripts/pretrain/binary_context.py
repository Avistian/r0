"""An offline binary context filter. The training and scoring defaults never invoke it."""

import numpy as np


def _auc(positive, negative):
    ordered = np.sort(negative)
    left = np.searchsorted(ordered, positive, side="left")
    right = np.searchsorted(ordered, positive, side="right")
    return (left + right).mean() / (2 * len(ordered))


def select(labels, probability):
    """Return original row indices and the reason for the decision.

    The caller supplies P(class 1) from labeled rows to held-out rows. Fit each
    fold's preprocessing on its labeled rows only. Preserve the final queries
    outside both folds and recompute packing after any removals.
    """
    y = np.asarray(labels)
    if y.ndim != 1 or y.dtype.kind not in "iu" or not np.array_equal(np.unique(y), [0, 1]):
        raise ValueError("expected both binary classes in a label vector")
    all_rows = np.arange(len(y))
    groups = [np.flatnonzero(y == k) for k in range(2)]
    if len(y) < 128 or min(map(len, groups)) < 12:
        return all_rows, "limited_support"

    # Split each observed class reproducibly, independent of how it was named.
    fold = np.empty(len(y), dtype=bool)
    for indices in groups:
        shuffled = np.random.default_rng([451717, int(indices[0])]).permutation(indices)
        fold[shuffled] = np.arange(len(indices)) % 2
    p = np.empty(len(y))
    for held in (fold, ~fold):
        probe = all_rows[held]
        estimate = np.asarray(probability(all_rows[~held], probe))
        if (
            estimate.shape != probe.shape
            or estimate.dtype.kind != "f"
            or not (np.isfinite(estimate).all() and (estimate >= 0).all() and (estimate <= 1).all())
        ):
            raise ValueError("invalid held-out probability vector")
        p[probe] = estimate

    if _auc(p[groups[1]], p[groups[0]]) < 0.8:
        return all_rows, "weak_ranking"
    assigned = np.round(np.where(y == 1, p, 1 - p), 10)

    def proposals(ids):
        # Protect rare classes from a classifier that only predicts the majority.
        conflicts = ids[assigned[ids] < min(0.15, len(ids) / len(y))]
        rank = np.argsort(assigned[conflicts], kind="stable")
        return conflicts[rank[: len(ids) // 4]]

    left, right = map(proposals, groups)
    if not len(left) or not len(right):
        return all_rows, "no_bidirectional_conflict"
    candidates = np.sort(np.concatenate((left, right)))
    # Isolated contradictions also occur on clean tables near the decision boundary.
    if len(candidates) * 25 < len(y):
        return all_rows, "sparse_conflict"
    order = np.argsort(assigned[candidates], kind="stable")
    remove = candidates[order[: len(y) // 20]]
    return np.setdiff1d(all_rows, remove, assume_unique=True), "filtered"
