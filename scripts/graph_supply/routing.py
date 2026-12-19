"""Apply the #367 FP32 response laws to newly generated, width-512 graph inputs."""

import time

import numpy as np

from . import source
from .demand import context_size
from .graph import SLAB, Refused

VERSION = "graph-supply-history-schema-v2"

# The live queue cannot hold a 1,152-table ranking pool. Replay the native
# cutoffs from each frozen #367 ordinary block, regression then classification.
# The supporting synthetic ledger has SHA-256
# 917726d68cb5f9f2064bb0a7fb3c4f53d72f22c2c7ea820ea8f55ed325ab60a8.
# They separate all 245/360 and 328/792 selected native slots in each block.
CUTS = (
    (0.3863442204594555, 0.6366412213740458),
    (0.3319361487636727, 0.6020236087689713),
    (0.414319920371948, 0.6265270506108203),
    (0.4001188259616524, 0.6440677966101696),
    (0.3537411061227598, 0.593939393939394),
    (0.4646376136680084, 0.5753086419753086),
    (0.4022241717290196, 0.648686030428769),
    (0.31582944963855797, 0.5991379310344828),
)
_HISTORY = (52, 9, 5, 4, 22, 6, 2)
_SETTINGS = (0, 1, 2, 2, 2, 2, 2)
# Remaining ordinary slots per block after the pinned split. Classification
# also has graph-augmented curved responses. Neither arm changes physical width.
_CURVED = ((0, 20, 19, 19, 19, 19, 19), (133, 56, 55, 55, 55, 55, 55))


def _family(address, weights):
    rng = np.random.default_rng([36785, 51, address])
    idx = int(rng.integers(sum(weights)))
    for i, count in enumerate(weights):
        if idx < count:
            return i
        idx -= count
    raise AssertionError("unassigned response")


def history_family(address):
    from mixture367.pilot_response import FAMILIES

    idx = _family(address, _HISTORY)
    return FAMILIES[idx], _SETTINGS[idx]


def levels(codes, stats):
    """Keep the original kind for each source column after changing its position."""
    if stats["operation"] == "permuted":
        order = stats["column_order"]
        if sorted(order) != list(range(len(codes))):
            raise ValueError("invalid History permutation")
        return tuple(codes[i] for i in order)
    if stats["operation"] == "quantized":
        # Up to nine cuts, preserving the original kind without reading any query.
        return tuple(max(10, k) if k else 0 for k in codes)
    return codes


def render(job, x, y, stats, *, scorer=None):
    """Route before OOB selection. Only the resulting task may enter the learner."""
    from mixture367 import pilot_response as pilot

    if scorer is None:
        scorer = source.routing_score
    started = time.monotonic()
    n = min(SLAB, context_size(job.rows))
    classification = bool(job.classes)
    # #367 response streams encode the target type in the address modulo three.
    i = job.address * 3 + int(classification)
    assigned = job.classes or None
    if job.group == "history":
        family, setting = history_family(job.address)
        params = dict(address=i, family=family, setting=setting)
        if family == pilot.GRAPH and classification:
            stats["cutoff"] = 0.1
            params["signal"] = scorer(x, y, job.classes, n, stats)
        z, target, operation = pilot.history(x, y, params, n, assigned=assigned, schema=stats)
    elif job.group == "nine-wide":
        block = (job.slot // 200) % len(CUTS)
        cutoff = CUTS[block][int(classification)]
        stats.update(cutoff=cutoff, routing_block=86 + block)
        score = scorer(x, y, job.classes, n, stats)
        if score >= cutoff:
            family, z, target, operation = pilot.GRAPH, x, y, "native"
        else:
            family = pilot.FAMILIES[_family(job.address, _CURVED[int(classification)])]
            z, operation = x, "curved"
            target = pilot.response(x, y, i, family, n, assigned=assigned)
    else:
        raise ValueError("unknown routed source")
    stats.update(
        response_family=family,
        response_address=i,
        operation=operation,
        response_s=time.monotonic() - started - stats.get("routing_s", 0.0),
    )
    if operation == "narrow":
        raise Refused("narrow history operation outside the width-512 schedule")
    if (
        z.shape != x.shape
        or target.shape != y.shape
        or z.dtype != x.dtype
        or target.dtype != y.dtype
    ):
        raise ValueError("response changed declared dimensions or precision")
    if not np.isfinite(target).all():
        raise Refused("nonfinite response")
    return z, target
