"""Missingness policy for the context-only #367 draw, limited to Stage A.

The frozen hash representation uses little-endian doubles and canonical
missing values. Generation and learner inputs stay in float32. Never hash
query rows, file names, episode IDs or archive hashes to choose a variant.
"""

import hashlib
import json
import time
from collections import defaultdict
from dataclasses import asdict, dataclass
from functools import lru_cache

import numpy as np

RECIPE = "C128M6"
VERSION = "context-observation-367-m6-v1"
RATES = (0.004, 0.025, 0.10, 0.26)


@dataclass(frozen=True)
class Policy:
    mode: str
    rate: float
    seed: int


def context_key(features, labels, categorical, classes):
    if (
        features.ndim != 2
        or labels.shape != (len(features),)
        or not 1 <= len(features) <= 3072
        or not 0 <= categorical <= features.shape[1] <= 512
        or not 0 <= classes <= 10
        or np.isinf(features).any()
        or not np.isfinite(labels).all()
    ):
        raise ValueError("invalid labeled context")
    meta = [*features.shape, int(categorical), int(classes)]
    h = hashlib.sha256(b"r0-367-context-draw-v1")
    h.update(json.dumps(meta, separators=(",", ":")).encode())
    for array in (features, labels):
        canonical = array.astype("<f8", order="C", copy=True)
        canonical[canonical == 0] = 0
        canonical[np.isnan(canonical)] = np.nan
        h.update(memoryview(canonical).cast("B"))
    return h.hexdigest()


def variant(key):
    """The first 32 bits choose a table. Subsequent bits set its policy."""
    digest = hashlib.sha256(b"mask-367-v1" + bytes.fromhex(key)).digest()
    if int.from_bytes(digest[:4], "big") % 100 >= 6:
        return None
    return Policy(
        "conditional" if digest[4] & 16 else "random",
        RATES[digest[4] & 3],
        int.from_bytes(digest[5:13], "big"),
    )


def apply(features, levels, context, policy):
    """Apply one context-derived policy to all rows, preserving the conditional driver."""
    if (
        features.ndim != 2
        or not 2 <= len(levels) == features.shape[1] <= 512
        or not 1 <= context < len(features) <= 4096
        or context > 3072
        or not np.isfinite(features[:context]).all()
        or np.isinf(features).any()
        or policy.rate not in RATES
        or policy.mode not in ("random", "conditional")
    ):
        raise ValueError("invalid observation policy or shape")
    rng = np.random.default_rng([36778, policy.seed])
    scores = rng.random(features.shape, dtype=np.float32)
    if policy.mode == "random":
        missing = scores < policy.rate
    else:
        numeric = np.flatnonzero(np.asarray(levels) == 0)
        driver = int(rng.choice(numeric if numeric.size else len(levels)))
        column = features[:, driver]
        training = np.sort(column[:context])
        rank = (training.searchsorted(column) + training.searchsorted(column, side="right")) / (
            2 * context
        )
        if rng.integers(2):
            rank = 1 - rank
        missing = scores < (policy.rate * (0.2 + 1.6 * rank))[:, None]
        missing[:, driver] = False
    result = features.copy()
    result[missing] = np.nan
    return result


# Counts reconstructed from the second frozen draw, by (class count or
# binary stratum). Columns are original fresh slots, complete supplementary
# slots, then supplementary requests at each of RATES. Conditional masks
# are the second and fourth rates in that factorial design.
TEMPLATES = {
    "rare": (912, 374, 88, 96, 106, 104),
    "other": (1226, 18, 8, 4, 6, 8),
    0: (30, 119, 31, 26, 35, 34),
    3: (0, 16, 18, 0, 0, 0),
    4: (0, 18, 0, 17, 0, 0),
    5: (0, 19, 0, 0, 16, 0),
    6: (0, 17, 0, 0, 0, 17),
    7: (2, 16, 17, 0, 0, 0),
    8: (0, 18, 0, 16, 0, 0),
    9: (0, 18, 0, 0, 16, 0),
    10: (1, 16, 0, 0, 0, 17),
}


@lru_cache(maxsize=1)
def _slots():
    from . import strata

    # Membership is independent of observed labels and arrival order.
    result = {}
    cells = defaultdict(list)
    for slot in range(10000):
        group, k, tag = strata.role(slot)
        if group == "typed":
            cells[tag or k].append(slot)
    rng = np.random.default_rng(3677006)
    for cell, counts in TEMPLATES.items():
        labels = [i for i, n in enumerate(counts) for _ in range(n)]
        rng.shuffle(labels)
        result.update(zip(cells[cell], labels, strict=True))
    return result


def template(slot):
    """Fixed typed position in one 10,000-table cycle, independent of retries."""
    return _slots()[slot % 10000]


def selection(job, values, labels, levels):
    # All caller inputs are already limited to the training context.
    arm = job.group
    if arm == "typed":
        column = template(job.slot)
        if column:
            if column == 1:
                return "supplement", None
            mode = "conditional" if column % 2 else "random"
            return "supplement", Policy(mode, RATES[column - 2], job.address)
        arm = "fresh"
    if arm not in ("fresh", "history", "nine-wide") or np.isnan(values).any():
        return arm, None
    key = context_key(values, labels, int(np.count_nonzero(levels)), job.classes)
    return arm, variant(key)


def present(job, x, y, levels, context, stats):
    """Mask after response selection. A failed presentation consumes its address."""
    from . import graph, source

    started = time.monotonic()
    arm, choice = selection(job, x[:context], y[:context], levels)
    before = np.isnan(x[:context]).any()
    stats.update(
        observation=VERSION,
        mask_group=arm,
        prior_missing=bool(before),
        mask=None if choice is None else asdict(choice),
        missing=bool(before),
    )
    try:
        if choice is None:
            return x
        for key in ("oob", "pvalue", "filter_s", "filter_engine", "screen_s"):
            if key in stats:
                stats["base_" + key] = stats.pop(key)
        changed = apply(x, levels, context, choice)
        mask = np.isnan(changed[:context])
        categorical = np.asarray(levels) > 0
        stats.update(missing=bool(mask.any()), masked_cells=int(mask.sum()))
        if not stats["missing"] or (categorical.any() and not mask[:, categorical].any()):
            raise graph.Refused("missingness_absent")
        previous = stats["active"]
        source.screen(changed, y, levels, job.classes, context, route=False, stats=stats)
        if stats["active"] < previous:
            raise graph.Refused("constant_after_mask")
        return changed
    finally:
        stats["observation_s"] = time.monotonic() - started
