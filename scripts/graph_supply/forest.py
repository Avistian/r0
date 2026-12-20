"""Bounded dense ExtraTrees OOB predictions. Keep the existing statistical test."""

import ctypes as c
import subprocess
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from r0.modules.priors import (
    TabICLFilterOptions,
    filter_statistics,
    filter_targets,
)

VERSION = "graph-supply-oob-fp32-v2"
SIGNAL_VERSION = "graph-supply-routing-fp32-v2"


@lru_cache(maxsize=1)
def install():
    with TemporaryDirectory() as work:
        source = Path(__file__).with_suffix(".c")
        path = Path(work) / "forest.so"
        subprocess.run(
            [
                "gcc",
                "-O3",
                "-march=native",
                "-fno-math-errno",
                "-ffp-contract=off",
                "-fopenmp-simd",
                "-fPIC",
                "-shared",
                str(source),
                "-lm",
                "-o",
                str(path),
            ],
            check=True,
            timeout=60,
        )
        fn = c.CDLL(str(path)).predict_forest
        fn.argtypes = [c.c_void_p] * 2 + [c.c_int] * 5 + [c.c_void_p] * 3
        fn.restype = c.c_int
        return fn


def labels(y, classification):
    return filter_targets(y, classification, TabICLFilterOptions().limits)


@lru_cache(maxsize=16)
def _schedule(n, train):
    # Reproduce the pinned estimator's two separate RandomState streams per tree.
    bootstrap = n == train
    trees, seed = (25, 1) if bootstrap else (16, 36831)
    upper = np.iinfo(np.int32).max
    random = np.random.RandomState(seed)  # noqa: NPY002
    seeds = random.randint(upper, size=trees)
    states = np.empty(trees, np.uint32)
    weights = np.zeros((trees, n), np.int32)
    for i, tree in enumerate(seeds):
        states[i] = np.random.RandomState(tree).randint(upper)  # noqa: NPY002
        if bootstrap:
            samples = np.random.RandomState(tree).randint(n, size=n)  # noqa: NPY002
            weights[i] = np.bincount(samples, minlength=n)
        else:
            weights[i, :train] = 1
    return weights, states


def _predict(x, y, train):
    if (
        x.ndim != 2
        or y.ndim != 2
        or len(x) != len(y)
        or not 1 <= train <= len(x) <= 4096
        or len(x) < 2
        or not 1 <= x.shape[1] <= 512
        or not 1 <= y.shape[1] <= 10
        or x.dtype != np.float32
        or y.dtype != np.float32
        or not np.isfinite(x).all()
        or not np.isfinite(y).all()
        or y.shape[1] > 1
        and not (np.all((y == 0) | (y == 1)) and (y.sum(1) == 1).all())
    ):
        raise ValueError("invalid dense forest input")
    x = np.ascontiguousarray(x)
    y = np.ascontiguousarray(y)
    weights, seeds = _schedule(len(x), train)
    out = np.empty_like(y)
    depth = 6 if train == len(x) else train
    code = install()(
        x.ctypes.data,
        y.ctypes.data,
        *x.shape,
        y.shape[1],
        len(seeds),
        depth,
        weights.ctypes.data,
        seeds.ctypes.data,
        out.ctypes.data,
    )
    if code:
        raise ValueError(f"invalid forest state {code}")
    return out


def oob(x, y):
    return _predict(x, y, len(x))


def backend(y, classification):
    # Large plateaus can make cancellation at pure descendants change the
    # next split. Stay with the pinned estimator on clustered responses.
    if not classification:
        counts = np.unique(y, return_counts=True)[1]
        if counts.max() > 2 or float(y.max()) - float(y.min()) < 1.0e-4 * float(np.abs(y).max()):
            return "sklearn-tied"
    return "dense"


def signal(pair, *, train, context, fp32):
    """Refuse overflow on both backends before finite loss / inf can look perfect."""
    from .graph import Refused

    with np.errstate(over="raise", invalid="raise", divide="raise"):
        try:
            result = _checked_signal(pair, train=train, context=context, fp32=fp32)
        except FloatingPointError as exc:
            raise Refused("routing error arithmetic overflow") from exc
    if not np.isfinite(result[1]):
        raise Refused("nonfinite routing score")
    return result


def _checked_signal(pair, *, train, context, fp32):
    from r0.modules.generation import mixture_numeric
    from r0.modules.generation import routing_signal as _signal

    i, (x, y) = pair
    if not fp32 or not 1 <= train < context <= 4096 or len(y) < context or len(x) < context:
        raise ValueError("invalid bounded routing request")
    if i % 3 or backend(y[:context], False) != "dense":
        return _signal(pair, train=train, context=context, fp32=True)
    target = y[:context]
    errors = np.sum((target[train:] - target[:train].mean()) ** 2)
    if not errors:
        return i, -1.0
    z = mixture_numeric(x[:context], train)
    pred = _predict(z, target[:, None], train)[train:, 0]
    loss = np.sum((target[train:] - pred) ** 2)
    return i, float(1 - loss / errors)


def gate(x, y, classification, *, fp32):
    # A finite aggregate error does not imply a finite bootstrap. A rare
    # response can appear many times within a single resample. Catch both
    # backends before comparisons turn an infinity into an apparent win.
    with np.errstate(over="raise", invalid="raise"):
        try:
            return _checked_gate(x, y, classification, fp32=fp32)
        except FloatingPointError as exc:
            raise ValueError("filter error arithmetic overflow") from exc


def _checked_gate(x, y, classification, *, fp32):
    from r0.modules.generation import mixture_gate as reference

    if not fp32 or not 1 < len(x) <= 4096 or len(x) != len(y):
        raise ValueError("invalid bounded FP32 filter request")
    if backend(y, classification) != "dense":
        return reference(x, y, classification, fp32=True)
    if np.unique(y).size < 2:
        return 1.0, "constant target"
    if not np.any(np.ptp(x, axis=0)):
        return 1.0, "constant features"
    targets = labels(y, classification)
    options = TabICLFilterOptions(filter_unpredictable_datasets=True)
    stats = filter_statistics(targets, oob(x, targets), options, fp32=True)
    return stats.pvalue, "unpredictable" if stats.filtered else "accepted"
