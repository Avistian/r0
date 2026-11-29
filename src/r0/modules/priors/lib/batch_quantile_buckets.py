"""Frozen whole-batch sklearn uniform quantiles and inclusive random buckets."""

import hashlib
import math
from dataclasses import dataclass
from typing import Any, cast

import numpy as np
import sklearn  # pyright: ignore[reportMissingTypeStubs]
from numpy.typing import NDArray
from sklearn.preprocessing import QuantileTransformer  # pyright: ignore[reportMissingTypeStubs]

from r0.modules.priors.lib.generator_snapshot import GeneratorSnapshot, snapshot_generator


def _values(values: NDArray[np.float64]) -> NDArray[np.float64]:
    if (
        type(values) is not np.ndarray
        or values.dtype != np.float64
        or values.ndim != 1
        or not 1 <= len(values) <= 20000
        or not np.isfinite(values).all()
    ):
        raise ValueError("batch quantiles require 1..20000 finite float64 values")
    return values


@dataclass(frozen=True, slots=True)
class BatchQuantileBuckets:
    quantiles: tuple[float, ...]
    cuts: tuple[float, ...]
    rows: int
    calibration_sha256: str
    initial_rng: GeneratorSnapshot
    final_rng: GeneratorSnapshot
    sklearn_version: str = sklearn.__version__
    lifecycle: str = "whole-batch-fit-v1"
    version: str = "sklearn-uniform-inclusive-buckets-v1"

    def __post_init__(self) -> None:
        if (
            self.version != "sklearn-uniform-inclusive-buckets-v1"
            or self.lifecycle != "whole-batch-fit-v1"
            or self.sklearn_version != sklearn.__version__
            or type(self.rows) is not int
            or not 1 <= self.rows <= 20000
            or type(self.quantiles) is not tuple
            or len(self.quantiles) != min(1000, self.rows)
            or any(type(q) not in (int, float) or not math.isfinite(q) for q in self.quantiles)
            or any(a > b for a, b in zip(self.quantiles, self.quantiles[1:], strict=False))
            or type(self.cuts) is not tuple
            or not 2 <= len(self.cuts) <= 1024
            or any(type(c) is not float or not 0 <= c <= 1 for c in self.cuts)
            or self.cuts[-1] != 1.0
            or any(a > b for a, b in zip(self.cuts, self.cuts[1:], strict=False))
            or type(self.calibration_sha256) is not str
            or len(self.calibration_sha256) != 64
            or any(c not in "0123456789abcdef" for c in self.calibration_sha256)
            or type(self.initial_rng) is not GeneratorSnapshot
            or type(self.final_rng) is not GeneratorSnapshot
        ):
            raise ValueError("invalid frozen whole-batch quantile buckets")
        rng = self.initial_rng.restore()
        expected = tuple(float(v) for v in np.sort(rng.uniform(size=len(self.cuts) - 1))) + (1.0,)
        if self.cuts != expected or snapshot_generator(rng) != self.final_rng:
            raise ValueError("batch bucket cuts differ from retained RNG replay")

    def uniform(self, values: NDArray[np.float64]) -> NDArray[np.float64]:
        """Apply retained knots, including sklearn ties and endpoint conventions."""
        values = _values(values)
        transformer: Any = QuantileTransformer(output_distribution="uniform")
        transformer.n_features_in_ = 1
        transformer.n_quantiles_ = len(self.quantiles)
        transformer.references_ = np.linspace(0, 1, len(self.quantiles))
        transformer.quantiles_ = np.asarray(self.quantiles, dtype=np.float64)[:, None]
        return cast(NDArray[np.float64], transformer.transform(values[:, None])[:, 0])

    def apply(self, values: NDArray[np.float64]) -> NDArray[np.int64]:
        """First inclusive upper cut, so an exact cut belongs to the lower bucket."""
        return np.searchsorted(self.cuts, self.uniform(values), side="left").astype(np.int64)


def fit_batch_quantile_buckets(
    values: NDArray[np.float64], *, classes: int, rng: np.random.Generator
) -> BatchQuantileBuckets:
    """Fit the supplied entire batch, then sample cuts atomically on the caller stream.

    This historical source lifecycle uses query rows when the supplied batch includes
    them. It must not be labelled context-fitted preprocessing. No subsampling or
    retry occurs; the independent fitted tree is not refitted here.
    """
    values = _values(values)
    if type(classes) is not int or not 2 <= classes <= 1024:
        raise ValueError("batch buckets require 2..1024 classes")
    initial = snapshot_generator(rng)
    active = initial.restore()
    transformer: Any = QuantileTransformer(
        n_quantiles=min(1000, len(values)),
        output_distribution="uniform",
        subsample=len(values),
    )
    transformer.fit(values[:, None])
    result = BatchQuantileBuckets(
        tuple(float(v) for v in transformer.quantiles_[:, 0]),
        tuple(float(v) for v in np.sort(active.uniform(size=classes - 1))) + (1.0,),
        len(values),
        hashlib.sha256(values.astype("<f8", copy=False).tobytes()).hexdigest(),
        initial,
        snapshot_generator(active),
    )
    rng.bit_generator.state = active.bit_generator.state
    return result


def batch_quantile_buckets_from_dict(value: Any) -> BatchQuantileBuckets:
    if type(value) is not dict:
        raise ValueError("batch quantile buckets must be an object")
    data = cast(dict[str, Any], value).copy()
    if set(data) != {
        "quantiles",
        "cuts",
        "rows",
        "calibration_sha256",
        "initial_rng",
        "final_rng",
        "sklearn_version",
        "lifecycle",
        "version",
    }:
        raise ValueError("batch quantile bucket fields differ")
    for key in ("quantiles", "cuts"):
        if type(data[key]) is not list:
            raise ValueError("batch quantile arrays must be lists")
        data[key] = tuple(cast(list[Any], data[key]))
    for key in ("initial_rng", "final_rng"):
        if type(data[key]) is not dict:
            raise ValueError("batch bucket RNG must be an object")
        data[key] = GeneratorSnapshot(**data[key])
    return BatchQuantileBuckets(**data)
