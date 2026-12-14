"""Context-fitted observation and context-only OOB eligibility for synthetic mixtures."""

import hashlib
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from r0.modules.episodes import Episode, Feature, Row, Target, Value
from r0.modules.priors.lib.tabicl_filter import (
    TabICLFilterOptions,
    filter_statistics,
    filter_targets,
)

Array = NDArray[Any]


@dataclass(frozen=True)
class MixtureTable:
    x: Array
    y: Array
    context: int
    categories: tuple[int, ...]
    classification: bool
    class_count: int
    original_ceiling: float | None
    ceiling: float | None
    pvalue: float
    reason: str
    identity: str

    @property
    def accepted(self) -> bool:
        return self.reason == "accepted"

    def episode(self) -> Episode:
        if not self.accepted:
            raise ValueError(f"rejected mixture proposal: {self.reason}")
        features = tuple(
            Feature(f"x{i}", "categorical" if n else "continuous")
            for i, n in enumerate(self.categories)
        )

        def cell(v: float, n: int) -> Value:
            return None if np.isnan(v) else str(int(v)) if n else float(v)

        rows = tuple(
            Row(f"r{i}", tuple(cell(v, n) for v, n in zip(row, self.categories, strict=True)))
            for i, row in enumerate(self.x)
        )
        labels: tuple[Target, ...] = tuple(
            str(int(t)) if self.classification else float(t) for t in self.y
        )
        classes = tuple(str(i) for i in range(self.class_count)) if self.classification else ()
        if self.classification and any(t not in classes for t in labels):
            raise ValueError("unseen class in query")
        n = self.context
        return Episode(
            self.identity,
            self.identity,
            "binary" if len(classes) == 2 else "multiclass" if classes else "regression",
            features,
            rows[:n],
            labels[:n],
            rows[n:],
            labels[n:],
            classes,
            "declared source vocabulary" if classes else None,
        )


def mixture_numeric(x: Array, n: int) -> Array:
    """Bounded context-only imputation and scaling, shared with the diagnostic probes."""
    if not np.isfinite(x[:n]).any(axis=0).all():
        raise ValueError("no finite context observation for a feature")
    scale = np.maximum(1, np.nanmax(np.abs(x[:n]), axis=0))
    z = np.clip(x / scale, -1e8, 1e8)
    mean = np.nanmean(z[:n], axis=0)
    return np.clip(
        (np.where(np.isnan(z), mean, z) - mean) / np.maximum(np.nanstd(z[:n], axis=0), 1e-12),
        -1e4,
        1e4,
    )


def observe_features(
    x: Array, n: int, cats: list[int], rng: np.random.Generator, *, core: bool
) -> Array:
    ids = [i for i, c in enumerate(cats) if not c]
    z = mixture_numeric(x, n)
    if not core and len(ids) > 1:
        # Keep some original signal in every channel. Share a small set of latent factors.
        anchors = rng.choice(ids, size=max(1, len(ids) // 5), replace=False)
        z[:, ids] = 0.55 * z[:, ids] + 0.84 * z[:, rng.choice(anchors, size=len(ids))]
    fraction = float(np.clip(rng.uniform(-0.5, 1.2), 0, 1))
    maximum = int(np.exp(rng.uniform(np.log(2), np.log(10))))
    for j in ids:
        if rng.random() < fraction:
            levels = int(np.exp(rng.uniform(np.log(2), np.log(maximum + 1))))
            edges = np.quantile(z[:n, j], np.arange(1, levels) / levels)
            x[:, j] = np.searchsorted(edges, z[:, j])
            cats[j] = levels
        elif not core:
            v = z[:, j]
            skew = rng.random()
            x[:, j] = np.expm1(np.clip(v, -5, 5)) if skew < 0.15 else v**3 if skew < 0.3 else v
    if not core and rng.random() < 0.5:
        # MCAR or feature-dependent observation loss, independent of all targets.
        rate = rng.uniform(0.01, 0.15)
        chance = rate if rng.random() < 0.5 else rate * (0.25 + 1.5 * (z[:, 0:1] > 0))
        x[rng.random(x.shape) < chance] = np.nan
    return x


def gate(x: Array, y: Array, classification: bool, *, fp32: bool = False) -> tuple[float, str]:
    from sklearn.ensemble import ExtraTreesRegressor  # pyright: ignore[reportMissingTypeStubs]

    if np.unique(y).size < 2:
        return 1.0, "constant target"
    if not np.any(np.ptp(x, axis=0)):
        return 1.0, "constant features"
    options = TabICLFilterOptions(filter_unpredictable_datasets=True)
    outputs = filter_targets(y, classification, options.limits)
    model: Any = ExtraTreesRegressor(
        n_estimators=25, max_depth=6, bootstrap=True, oob_score=True, random_state=1, n_jobs=1
    )
    model.fit(x, outputs[:, 0] if outputs.shape[1] == 1 else outputs)
    stats = filter_statistics(
        outputs,
        np.asarray(model.oob_prediction_, dtype=np.float32 if fp32 else np.float64).reshape(
            outputs.shape
        ),
        options,
        fp32=fp32,
    )
    return stats.pvalue, "unpredictable" if stats.filtered else "accepted"


def observe(
    *,
    x: Array,
    y: Array,
    probabilities: Array | None,
    context: int,
    categories: tuple[int, ...],
    seed: int,
    index: int,
    classification: bool,
    class_count: int,
    transform: str,
    temperature: float | None,
    identity: str,
    fp32: bool = False,
) -> MixtureTable:
    if fp32 and (
        x.dtype != np.float32
        or y.dtype != (np.int64 if classification else np.float32)
        or probabilities is not None
        and probabilities.dtype != np.float32
    ):
        raise ValueError("expected FP32 pilot features, scores and continuous targets")
    if fp32 and (transform != "unchanged" or temperature is not None):
        raise ValueError("pilot FP32 accepts only unchanged observations")
    dtype = np.float32 if fp32 else np.float64
    x = np.array(x, dtype=dtype, copy=True)
    y = np.array(y, copy=True)
    if (
        x.ndim != 2
        or len(y) != len(x)
        or y.ndim != 1
        or not 1 <= context < len(y)
        or not np.isfinite(y).all()
        or np.isinf(x).any()
        or x.shape[1] < 1
    ):
        raise ValueError("bad mixture dimensions or values")
    if classification and (np.any(y < 0) or np.any(y >= class_count) or np.any(y != np.floor(y))):
        raise ValueError("invalid class labels")
    cats = list(categories or (0,) * x.shape[1])
    if len(cats) != x.shape[1]:
        raise ValueError("invalid category widths")
    raw = ceiling = None
    if classification and probabilities is not None and probabilities.size:
        prob = np.asarray(probabilities, dtype=dtype)
        if (
            prob.ndim != 2
            or len(prob) != len(y)
            or not 2 <= prob.shape[1] <= class_count
            or np.any(prob < 0)
            or not np.allclose(prob.sum(1), 1)
        ):
            raise ValueError("invalid probabilities")
        raw = ceiling = float(np.max(prob, axis=1).mean())
        if temperature == 0:
            y = np.argmax(prob, axis=1)
            ceiling = 1.0
        elif temperature is not None:
            scaled = (prob / prob.max(1, keepdims=True)) ** (1 / temperature)
            scaled /= scaled.sum(1, keepdims=True)
            rng = np.random.default_rng([seed, index, 12])
            y = np.sum(rng.random((len(y), 1)) >= scaled.cumsum(1)[:, :-1], axis=1)
            ceiling = float(scaled.max(1).mean())
    if transform != "unchanged":
        x = observe_features(
            x, context, cats, np.random.default_rng([seed, index, 13]), core=transform == "core"
        )
    y = y.astype(np.int64 if classification else dtype)
    pvalue, reason = gate(
        mixture_numeric(x[:context], context), y[:context], classification, fp32=fp32
    )
    h = hashlib.sha256(identity.encode())
    h.update(str((index, context, tuple(cats), classification, x.shape)).encode())
    h.update(x.tobytes())
    h.update(y.tobytes())
    x.setflags(write=False)
    y.setflags(write=False)
    return MixtureTable(
        x,
        y,
        context,
        tuple(cats),
        classification,
        class_count,
        raw,
        ceiling,
        pvalue,
        reason,
        h.hexdigest(),
    )
