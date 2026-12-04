"""Retained Dirichlet masses and an explicit frozen quantile conversion policy."""

import math
from dataclasses import asdict, dataclass
from typing import Any, cast

import numpy as np
from numpy.typing import NDArray

from r0.modules.priors.lib.causal_limits import CausalLimits
from r0.modules.priors.lib.function_metadata import admit_function_metadata
from r0.modules.priors.lib.generator_snapshot import GeneratorSnapshot, snapshot_generator
from r0.modules.priors.lib.raw_draw_capture import RawDrawLedger, recorded_draw
from r0.modules.priors.lib.raw_draw_records import RawDrawLimits, RawDrawRecord
from r0.modules.priors.lib.representatives import record_fingerprint

_LIMITS = CausalLimits()
_RAW_LIMITS = RawDrawLimits()


@dataclass(frozen=True, slots=True)
class ClassFrequencyPrior:
    concentration: tuple[float, ...]
    version: str = "dirichlet-class-frequency-prior-v1"

    def __post_init__(self) -> None:
        if (
            self.version != "dirichlet-class-frequency-prior-v1"
            or type(self.concentration) is not tuple
            or not 2 <= len(self.concentration) <= 1024
            or any(
                type(a) not in (int, float) or not math.isfinite(a) or a <= 0
                for a in self.concentration
            )
        ):
            raise ValueError("class frequency requires 2..1024 finite positive concentrations")


@dataclass(frozen=True, slots=True)
class SupportRankClassPrior(ClassFrequencyPrior):
    version: str = "dirichlet-support-rank-prior-r0-v1"

    def __post_init__(self) -> None:
        if self.version != "dirichlet-support-rank-prior-r0-v1":
            raise ValueError("unsupported support rank prior version")
        ClassFrequencyPrior(self.concentration)


def class_frequency_prior_from_dict(data: dict[str, Any]) -> ClassFrequencyPrior:
    if type(data) is not dict or set(data) != {"concentration", "version"}:
        raise ValueError("class frequency prior fields differ")
    values = data["concentration"]
    if type(values) not in (tuple, list) or not 2 <= len(values) <= 1024:
        raise ValueError("class frequency concentrations require a bounded array")
    prior_type = (
        SupportRankClassPrior
        if data["version"] == "dirichlet-support-rank-prior-r0-v1"
        else ClassFrequencyPrior
    )
    return prior_type(tuple(values), data["version"])


@dataclass(frozen=True, slots=True)
class ClassFrequencyFit:
    prior: ClassFrequencyPrior
    calibration: tuple[float, ...]
    calibration_digest: str
    probabilities: tuple[float, ...]
    thresholds: tuple[float, ...]
    raw: tuple[RawDrawRecord, ...]
    initial: GeneratorSnapshot
    final: GeneratorSnapshot
    limits: CausalLimits
    raw_limits: RawDrawLimits
    version: str = "dirichlet-quantile-class-fit-r0-v1"

    def validate_replay(self) -> None:
        class_frequency_fit_from_dict(asdict(self), limits=self.limits)


def _admit(rows: int, classes: int, limits: CausalLimits) -> None:
    if (
        type(limits) is not CausalLimits
        or not 1 <= rows <= 20_000
        or classes > min(limits.node_channels, limits.total_channels)
        or 8 * rows + 512 * classes > limits.parameters
        or 128 * rows + 4096 * classes + 4 * 1024**2 > limits.working_bytes
    ):
        raise ValueError("class frequency fit exceeds row, class or resource limits")


def fit_class_frequencies(
    prior: ClassFrequencyPrior,
    values: NDArray[np.float64],
    *,
    rng: np.random.Generator,
    limits: CausalLimits = _LIMITS,
    raw_limits: RawDrawLimits = _RAW_LIMITS,
) -> ClassFrequencyFit:
    """Fit scalar cutpoints to supplied rows; do not enforce finite-sample class counts."""
    if type(prior) not in (ClassFrequencyPrior, SupportRankClassPrior):
        raise ValueError("class frequency requires a frozen prior")
    if type(values) is not np.ndarray or values.ndim != 1 or values.dtype != np.float64:
        raise ValueError("class frequency requires a one-dimensional float64 population")
    _admit(len(values), len(prior.concentration), limits)
    if not np.isfinite(values).all():
        raise ValueError("class frequency calibration must be finite")
    capture = RawDrawLedger(limits=raw_limits)
    with capture.transactions({"raw": rng}) as (streams, ledger):
        initial = snapshot_generator(streams["raw"])
        masses = np.array(
            [
                float(
                    recorded_draw(
                        streams["raw"],
                        ledger,
                        owner=("class-frequency",),
                        role=f"mass-{i}",
                        distribution="gamma",
                        shape=(),
                        parameters=(("concentration", alpha),),
                    )
                )
                for i, alpha in enumerate(prior.concentration)
            ]
        )
        if not np.isfinite(masses).all() or np.any(masses <= 0):
            raise ValueError("undefined Dirichlet mass; no clipping or retry")
        scaled = masses / masses.max()
        probabilities = scaled / scaled.sum()
        if np.any(probabilities <= 0):
            raise ValueError("Dirichlet normalization underflow; no repair")
        with np.errstate(over="ignore", invalid="ignore"):
            if type(prior) is SupportRankClassPrior:
                # Explicit inverse empirical CDF: observed support order statistics,
                # with right-sided class assignment retaining tied/absent classes.
                indices = np.maximum(
                    0, np.ceil(len(values) * probabilities.cumsum()[:-1]).astype(np.int64) - 1
                )
                if np.any(indices >= len(values)):
                    raise ValueError("invalid cumulative class mass; no repair")
                cutpoints = np.sort(values)[indices]
            else:
                cutpoints = cast(
                    NDArray[np.float64],
                    np.quantile(values, probabilities.cumsum()[:-1], method="linear"),
                )
        if not np.isfinite(cutpoints).all():
            raise ValueError("nonfinite class frequency thresholds; no repair")
        calibration = tuple(map(float, values))
        result = ClassFrequencyFit(
            prior,
            calibration,
            record_fingerprint(calibration),
            tuple(map(float, probabilities)),
            tuple(map(float, cutpoints)),
            ledger.freeze(),
            initial,
            snapshot_generator(streams["raw"]),
            limits,
            raw_limits,
            "dirichlet-support-rank-class-fit-r0-v1"
            if type(prior) is SupportRankClassPrior
            else "dirichlet-quantile-class-fit-r0-v1",
        )
        admit_function_metadata(asdict(result), limits)
        return result


def class_frequency_fit_from_dict(
    data: dict[str, Any], *, limits: CausalLimits = _LIMITS
) -> ClassFrequencyFit:
    admit_function_metadata(data, limits)
    try:
        if set(data) != set(ClassFrequencyFit.__dataclass_fields__):
            raise ValueError("class frequency record fields differ")
        if data["version"] not in (
            "dirichlet-quantile-class-fit-r0-v1",
            "dirichlet-support-rank-class-fit-r0-v1",
        ):
            raise ValueError("unsupported class frequency fit version")
        prior_data = data["prior"]
        if set(prior_data) != {"concentration", "version"}:
            raise ValueError("class frequency prior fields differ")
        prior = class_frequency_prior_from_dict(prior_data)
        calibration = data["calibration"]
        if type(calibration) not in (tuple, list):
            raise ValueError("class frequency calibration requires a sequence")
        declared = CausalLimits(**data["limits"])
        _admit(len(calibration), len(prior.concentration), limits)
        _admit(len(calibration), len(prior.concentration), declared)
        if any(type(v) not in (int, float) or not math.isfinite(v) for v in calibration):
            raise ValueError("class frequency calibration must be finite")
        if record_fingerprint(tuple(calibration)) != data["calibration_digest"]:
            raise ValueError("class frequency calibration digest differs")
        initial = GeneratorSnapshot(**data["initial"])
        replay = fit_class_frequencies(
            prior,
            np.asarray(calibration, dtype=np.float64),
            rng=initial.restore(),
            limits=declared,
            raw_limits=RawDrawLimits(**data["raw_limits"]),
        )
        if record_fingerprint(asdict(replay)) != record_fingerprint(data):
            raise ValueError("class frequency replay differs")
        return replay
    except (TypeError, KeyError, OverflowError, RecursionError) as error:
        raise ValueError("malformed class frequency fit") from error


def apply_class_frequencies(
    fit: ClassFrequencyFit, values: NDArray[np.float64]
) -> NDArray[np.int64]:
    """Use frozen thresholds; ties go to the higher class, preserving missing classes."""
    if type(fit) is not ClassFrequencyFit:
        raise ValueError("class frequency transform requires its retained fit")
    fit.validate_replay()
    if type(values) is not np.ndarray or values.ndim != 1 or values.dtype != np.float64:
        raise ValueError("class frequency queries require one-dimensional float64 values")
    _admit(len(values), len(fit.prior.concentration), fit.limits)
    if not np.isfinite(values).all():
        raise ValueError("class frequency queries must be finite")
    return np.asarray(np.searchsorted(fit.thresholds, values, side="right"), dtype=np.int64)
