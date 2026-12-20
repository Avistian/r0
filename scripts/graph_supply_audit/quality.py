"""Descriptive signal checks on synthetic labeled contexts only.

The #367 diagnostic uses 3 disjoint samples of 1,024 labeled rows. Here
both populations get the same support budget, even on very short tables.
Scale the tree minimum leaf count with the training fold. Selection did
not see the new addresses. Never use these statistics for admission.
"""

import warnings
from collections import defaultdict

import numpy as np
from lightgbm import LGBMClassifier, LGBMRegressor
from mixture367.mixture_validation import relative_skill

from r0.modules.generation import mixture_numeric


def slices(available, support, key):
    """Preserve the original archive permutation and shorten each part equally."""
    if not 96 <= support <= available <= 3072:
        raise ValueError("invalid signal support")
    rng = np.random.default_rng([36776, int(key[:16], 16)])
    ids = rng.permutation(available)[: 3 * (available // 3)]
    return ids.reshape(3, -1)[:, : support // 3]


def evaluate(x, y, classes, categories, *, shuffle=None):
    """Compare Brier or squared error to a predictor fitted on the training rows."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if (
        x.shape != (len(y), len(categories))
        or y.ndim != 1
        or not 32 <= len(y) <= 1024
        or not np.isfinite(y).all()
        or np.isinf(x).any()
    ):
        raise ValueError("unexpected context sample")
    n = 3 * len(y) // 5
    train, test = y[:n], y[n:]
    if shuffle is not None:
        train = np.random.default_rng([36796, shuffle]).permutation(train)
    if classes:
        if np.any((y < 0) | (y >= classes) | (y != np.floor(y))):
            raise ValueError("classification outside vocabulary")
        prior = np.bincount(train.astype(int), minlength=classes) / n
        truth = np.eye(classes)[test.astype(int)]
    else:
        prior = train.mean()
        truth = test
    baseline = float(np.sum(np.square(truth - prior)) / len(test))
    loss = baseline
    split = None
    present = np.isfinite(x[:n]).any(axis=0)
    if present.any() and np.unique(train).size >= 2:
        z = mixture_numeric(x[:, present], n)
        estimator = LGBMClassifier if classes else LGBMRegressor
        model = estimator(
            n_estimators=24,
            num_leaves=12,
            n_jobs=1,
            verbosity=-1,
            random_state=0,
            min_child_samples=max(2, round(20 * n / 614)),
            force_col_wise=True,
        ).fit(z[:n], train)
        with warnings.catch_warnings():
            # The exact same unnamed matrix provides both fit and validation features.
            warnings.filterwarnings("ignore", "X does not have valid feature names, but LGBM")
            if classes:
                pred = np.zeros_like(truth)
                pred[:, model.classes_.astype(int)] = model.predict_proba(z[n:])
            else:
                pred = model.predict(z[n:])
        loss = float(np.sum(np.square(truth - pred)) / len(test))
        if classes == 2:
            import binary_signal

            rule = binary_signal.fit(x[:n], train, categories)
            brier = 2 * np.mean((rule.predict(x[n:]) - test) ** 2)
            split = float(relative_skill(brier, baseline))
    reduction = 1 - loss / baseline if baseline > 0 else None
    if not np.isfinite([loss, baseline, reduction or 0, split or 0]).all():
        raise ValueError("nonfinite signal estimate")
    return dict(loss=loss, baseline=baseline, reduction=reduction, split=split)


def features(x, categories):
    """Count variation among observed values on exactly the chosen labeled rows."""
    observed = np.asarray(x, dtype=np.float64)
    keep = np.isfinite(observed)
    lo = observed.min(axis=0, initial=np.inf, where=keep)
    hi = observed.max(axis=0, initial=-np.inf, where=keep)
    active = hi > lo
    return dict(
        columns=x.shape[1],
        categorical=int(sum(categories)),
        missing=bool(np.isnan(x).any()),
        active=int(active.sum()),
        active_categories=int((active & categories).sum()),
    )


def measure(x, y, classes, categories, *, support, key, slot):
    from contrast_probes import aggregate

    if len(x) != len(y):
        raise ValueError("only labeled context rows may be scored")
    ids = slices(len(y), support, key)
    vals = [evaluate(x[p], y[p], classes, categories) for p in ids]
    third = ids[2]
    control = evaluate(x[third], y[third], classes, categories, shuffle=slot)
    stats = aggregate(vals)
    observed = y[ids.ravel()]
    rare = (
        classes == 2
        and int(np.bincount(observed.astype(int), minlength=2).min()) <= 612 * len(observed) // 3072
    )
    return dict(
        **stats,
        check=vals[2]["reduction"],
        null=control["reduction"],
        undefined=sum(v["reduction"] is None for v in vals),
        **features(x[ids.ravel()], categories),
        two_level=bool(classes == 0 and np.unique(observed).size <= 2),
        imbalanced=bool(rare),
    )


def match(archive, accepted):
    """Match support budgets in each source, class and typed balance cell.

    Pair by width rank. The 187/13 engineering quota transfers exactly
    one History regression to Equal-weight. Break ties by identity, never
    by a target, a score, the outcome of the new mask or a retry count.
    """
    from .observation import BANK_INPUTS

    left, right = defaultdict(list), defaultdict(list)
    seen = set()
    for item in archive:
        row, arm, base, _ = item
        name = row["identity"]
        if name in seen:
            raise ValueError("duplicate archived identity")
        seen.add(name)
        if arm in BANK_INPUTS:
            arm = "supplement"
        elif arm == "equal-weight":
            arm = "equal"
        k = base["classes"]
        balance = None
        if arm in ("fresh", "supplement") and k == 2:
            balance = "rare" if base["minority"] <= 612 else "other"
        left[arm, k, balance].append((int(base["features"]["width"]), name, item))
    for slot, r in accepted.items():
        key = r.get("mask_group", r["group"]), r["classes"], r.get("balance")
        right[key].append((r["width"], slot))
    h, e = ("history", 0, None), ("equal", 0, None)
    if len(left[h]) != len(right[h]) + 1 or len(left[e]) != len(right[e]) - 1:
        raise ValueError("unexpected History or Equal-weight quota")
    transfer = min(left[h], key=lambda v: v[1])
    left[h].remove(transfer)
    left[e].append(transfer)
    result = {}
    for key in left.keys() | right.keys():
        if len(left[key]) != len(right[key]):
            raise ValueError(f"unmatched source quota for {key}")
        for (_, _, item), (_, slot) in zip(sorted(left[key]), sorted(right[key]), strict=True):
            result[slot] = item
    return result
