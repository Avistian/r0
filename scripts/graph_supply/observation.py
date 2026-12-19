"""Missingness policy for the context-only #367 draw, limited to Stage A.

The frozen hash representation uses little-endian doubles and canonical
missing values. Generation and learner inputs stay in float32. Never hash
query rows, file names, episode IDs or archive hashes to choose a variant.
"""

import hashlib
import json
from dataclasses import dataclass

import numpy as np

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
