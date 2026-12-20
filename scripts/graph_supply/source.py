"""Context-only screening and learner-ready inputs for live synthetic production."""

import time
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import torch
from mixture367.context_screen import recoded

from r0.modules.episodes import CompactPredictorView, Feature
from r0.modules.generation import mixture_numeric
from r0.modules.model import TabICLv2, TabICLv2Config, pack

from .forest import SIGNAL_VERSION, backend, gate
from .forest import VERSION as FILTER_VERSION
from .forest import signal as _signal
from .graph import SLAB, Refused


@lru_cache(maxsize=32)
def _strings(n):
    return tuple(map(str, range(n)))


def _tags(x, levels):
    kinds = np.where(np.asarray(levels) > 0, 3, 1).astype(np.uint8)
    tags = np.broadcast_to(kinds, x.shape).copy()
    tags[np.isnan(x)] = 0
    return tags


def _validate_categories(x, levels):
    # Compact views share one string pool. A valid pool index can still be
    # invalid for a feature with a smaller vocabulary.
    sizes = np.asarray(levels)
    categorical = sizes > 0
    if categorical.any():
        codes = x[:, categorical]
        invalid = (codes < 0) | (codes >= sizes[categorical]) | (codes != np.floor(codes))
        if (invalid & ~np.isnan(codes)).any():
            raise ValueError("invalid categorical code for declared feature domain")


def alias(x, y, levels, classes):
    """Same complete-relation checks for the decimal code dictionary used here.

    A missing predictor cannot prove a complete relation. Equal integer codes
    are equal strings, so classification never needs a dense string array.
    """
    if (y == y[0]).all():
        return "constant_target"
    if classes:
        if (x == y[:, None]).all(0).any():
            return "target_copy"
        _, first, idx = np.unique(y, return_index=True, return_inverse=True)
        codes = x[first]
        unique = (np.diff(np.sort(codes, axis=0), axis=0) > 0).all(0)
        candidates = unique & (x[::31] == codes[idx[::31]]).all(0)
        if candidates.any() and (x[:, candidates] == codes[:, candidates][idx]).all(0).any():
            return "class_recode"
    else:
        # Decimal integer dictionary entries cannot equal decimal float strings.
        if ((x == y[:, None]).all(0) & (np.asarray(levels) == 0)).any():
            return "target_copy"
        return recoded(x, _tags(x, levels), (), y.astype(np.float64), False)
    return None


def check_target(y, classes, context):
    """Reject before evaluating descendants, only on the first emitted support."""
    y = y[: min(context, SLAB)]
    if not np.isfinite(y).all():
        raise Refused("nonfinite context target")
    if (y == y[0]).all():
        raise Refused("constant_target")
    if classes and np.unique(y).size < classes:
        raise Refused("missing_context_class")


def screen(x, y, levels, classes, context, *, route, stats):
    """Fit generators' filters on at most the first 4,096 labeled rows."""
    n = min(context, SLAB)
    if n < 3 or len(x) < n or len(y) < n:
        raise ValueError("incomplete generator fit prefix")
    x, y = x[:n], y[:n]
    if np.isinf(x).any() or not np.isfinite(y).all():
        raise Refused("nonfinite context")
    if not np.isfinite(x).any(axis=0).all():
        raise Refused("no finite context observation for a feature")
    start = time.monotonic()
    stats.update(fit_rows=n, active=int(np.sum(np.nanmax(x, axis=0) > np.nanmin(x, axis=0))))
    if not stats["active"]:
        raise Refused("constant features")
    reason = alias(x, y, levels, classes)
    stats["screen_s"] = time.monotonic() - start
    if reason:
        raise Refused(reason)
    if classes:
        counts = np.bincount(y, minlength=classes)
        if len(counts) != classes:
            raise ValueError("unexpected context labels")
        stats["min_class"] = int(counts.min())
        if not stats["min_class"]:
            raise Refused("missing_context_class")
    stats["filter_version"] = FILTER_VERSION
    stats["filter_engine"] = backend(y, bool(classes))
    start = time.monotonic()
    try:
        p, decision = gate(mixture_numeric(x, n), y, bool(classes), fp32=True)
    except ValueError as exc:
        if str(exc) != "filter error arithmetic overflow":
            raise
        raise Refused(str(exc)) from exc
    stats.update(pvalue=p, oob=decision, filter_s=time.monotonic() - start)
    if decision != "accepted":
        raise Refused(decision)
    if route:
        routing_score(x, y, classes, n, stats)


def routing_score(x, y, classes, context, stats):
    n = min(context, SLAB)
    if not 3 <= n <= min(len(x), len(y)):
        raise ValueError("incomplete routing support")
    x, y = x[:n], y[:n]
    stats["signal_version"] = SIGNAL_VERSION
    stats["routing_engine"] = "sklearn-classifier" if classes else backend(y, False)
    start = time.monotonic()
    stats["routing_rows"] = min(2048, 2 * n // 3)
    score = _signal(
        (int(bool(classes)), (x, y)), train=stats["routing_rows"], context=n, fp32=True
    )[1]
    if not np.isfinite(score):
        raise Refused("nonfinite routing score")
    stats.update(signal=score, routing_s=time.monotonic() - start)
    return score


@dataclass
class Example:
    """CPU tensor inputs at the v2 column grouping boundary, plus separate loss labels."""

    values: np.ndarray
    support: np.ndarray
    labels: np.ndarray
    location: float
    scale: float


@lru_cache(maxsize=1)
def _encoder():
    # The rank mapping has no parameters and is the same at every model scale.
    return TabICLv2(
        TabICLv2Config(profile="cpu", v2_layout=True), rng=torch.Generator().manual_seed(367)
    )


@torch.no_grad()
def prepare(x, y, levels, classes, context):
    """Use the model's real packing. Only context targets are visible to the encoder."""
    n, f = x.shape
    if (
        len(levels) != f
        or not 1 <= f <= 512
        or len(y) != n
        or not 0 < context < n <= 60000
        or x.dtype != np.float32
        or y.dtype != (np.int64 if classes else np.float32)
        or np.isinf(x).any()
        or not np.isfinite(y).all()
    ):
        raise ValueError("invalid input to generator packing")
    if classes and (y.min() < 0 or y.max() >= classes):
        raise ValueError("invalid class code")
    encoder = _encoder()
    task = ("binary" if classes == 2 else "multiclass") if classes else "regression"
    targets = tuple(map(str, y[:context].tolist())) if classes else tuple(y[:context].tolist())
    # Column transforms are independent. Limit temporary packed features to ~4M cells.
    tile = max(1, (4 << 20) // n)
    values = np.empty(x.shape, np.float32)
    for j in range(0, f, tile):
        sub = x[:, j : j + tile]
        kinds = levels[j : j + tile]
        _validate_categories(sub, kinds)
        tags = _tags(sub, kinds)
        features = tuple(
            Feature(f"x{i}", "categorical" if k else "continuous") for i, k in enumerate(kinds, j)
        )
        view = CompactPredictorView(
            task,
            features,
            np.where(tags, sub, np.float32(0)),
            tags,
            _strings(max(kinds)),
            _strings(n),
            context,
            targets,
            _strings(classes),
            "declared" if classes else None,
        )
        packed = pack(view, encoder.packing, torch.device("cpu"))
        values[:, j : j + tile] = encoder._values(packed).numpy()
    if not np.isfinite(values).all():
        raise Refused("nonfinite packed values")
    return Example(
        values,
        packed.targets.numpy().reshape(-1),
        y[context:].copy(),
        packed.location,
        packed.scale,
    )
