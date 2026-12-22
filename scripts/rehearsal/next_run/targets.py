"""Loss-side safeguard for synthetic regression. Never filter on query targets."""

import numpy as np
import torch
from graph_supply import learner

BOUND = 32.0
VERSION = "synthetic-pinball-support32-v1"


def prepare(batch):
    """Preserve raw receipts and inputs. Bound the training label in support units.

    For predictions strictly inside the interval this subtracts a label-only
    constant from each affected pinball term. Beyond the boundary the objective
    deliberately targets the nearer endpoint. Real and synthetic validation
    continue to measure the original labels without this projection.
    """
    if not batch.records:
        raise ValueError("missing batch metadata")
    if batch.records[0]["classes"]:
        return learner.borrowed(batch), {}
    size, rows, width = batch.values.shape
    if not size or len(batch.records) != size or any(r["classes"] for r in batch.records):
        raise ValueError("inconsistent regression batch")
    batch.check(size, rows, width)
    loc = np.array([r["location"] for r in batch.records], dtype=np.float64)
    scale = np.array([r["scale"] for r in batch.records], dtype=np.float64)
    if not (np.isfinite(loc) & np.isfinite(scale) & (scale > 0)).all():
        raise ValueError("invalid regression location or scale")
    with np.errstate(over="ignore"):
        z = (batch.labels.astype(np.float64) - loc[:, None]) / scale[:, None]
    if not np.isfinite(z).all():
        raise ValueError("nonfinite normalized regression label")
    absolute = np.abs(z)
    maxima = absolute.max(axis=1)
    worst = int(maxima.argmax())
    y = np.clip(z, -BOUND, BOUND).astype(np.float32)
    scaled = learner.Tensors(
        torch.from_numpy(batch.values),
        torch.from_numpy(batch.support),
        torch.from_numpy(y),
    )
    return scaled, dict(
        version=VERSION,
        bound=BOUND,
        queries=int(y.size),
        tables=size,
        above_fp32=int(np.count_nonzero(absolute > np.finfo(np.float32).max)),
        bounded_queries=int(np.count_nonzero(absolute > BOUND)),
        bounded_tables=int(np.count_nonzero(maxima > BOUND)),
        over_10=int(np.count_nonzero(maxima > 10)),
        over_1k=int(np.count_nonzero(maxima > 1000)),
        max_abs_z=float(maxima[worst]),
        max_address=batch.records[worst]["address"],
        scale=float(scale[worst]),
        zero_pinball=float(absolute.mean() / 2),
        bounded_zero_pinball=float(np.abs(y).mean(dtype=np.float64) / 2),
    )
