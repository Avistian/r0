"""Rounded Gamma counts with explicit operational caps and complete raw replay."""

import math
from dataclasses import asdict, dataclass

import numpy as np

from r0.modules.priors.lib.generator_snapshot import GeneratorSnapshot, snapshot_generator
from r0.modules.priors.lib.raw_draw_capture import RawDrawLedger
from r0.modules.priors.lib.raw_draw_records import RawDrawLimits, RawDrawRecord

_RAW_LIMITS = RawDrawLimits()


@dataclass(frozen=True, slots=True)
class GammaCardinalityPrior:
    shape: float
    rate: float
    maximum: int
    rounding: str = "nearest-even"
    offset: int = 2
    version: str = "gamma-cardinality-prior-r0-v1"

    def __post_init__(self) -> None:
        if (
            self.version != "gamma-cardinality-prior-r0-v1"
            or any(
                type(v) not in (int, float) or not math.isfinite(v) or v <= 0
                for v in (self.shape, self.rate)
            )
            or type(self.offset) is not int
            or type(self.maximum) is not int
            or not 2 <= self.offset <= self.maximum <= 1024
            or self.rounding not in ("nearest-even", "floor", "ceil")
        ):
            raise ValueError(
                "Gamma cardinality requires positive shape/rate, rounding and 2..1024 cap"
            )

    def realize(self, gamma_unit: float) -> tuple[float, int]:
        if type(gamma_unit) is not float or not math.isfinite(gamma_unit) or gamma_unit <= 0:
            raise ValueError("Gamma cardinality draw is nonfinite or underflowed; no retry")
        value = gamma_unit / self.rate
        if not math.isfinite(value) or value <= 0:
            raise ValueError("Gamma cardinality scaling is nonfinite or underflowed; no retry")
        rounded = {"nearest-even": round, "floor": math.floor, "ceil": math.ceil}[self.rounding](
            value
        )
        count = rounded + self.offset
        if count > self.maximum:
            raise ValueError("Gamma cardinality exceeds declared maximum; no clipping or retry")
        return value, count


@dataclass(frozen=True, slots=True)
class SampledGammaCardinality:
    prior: GammaCardinalityPrior
    gamma_unit: float
    gamma_value: float
    count: int
    raw: tuple[RawDrawRecord, ...]
    initial: GeneratorSnapshot
    final: GeneratorSnapshot
    raw_limits: RawDrawLimits
    version: str = "sampled-gamma-cardinality-r0-v1"

    def validate_replay(self) -> None:
        from r0.modules.priors.lib.sampled_graph_decoding import construction_matches

        if self.version != "sampled-gamma-cardinality-r0-v1":
            raise ValueError("Gamma cardinality version differs")
        result = sample_gamma_cardinality(
            self.prior,
            rng=self.initial.restore(byte_limit=self.raw_limits.state_bytes),
            raw_limits=self.raw_limits,
        )
        if not construction_matches(result, asdict(self)):
            raise ValueError("Gamma cardinality differs from complete replay")


def sample_gamma_cardinality(
    prior: GammaCardinalityPrior,
    *,
    rng: np.random.Generator,
    raw_limits: RawDrawLimits = _RAW_LIMITS,
) -> SampledGammaCardinality:
    if type(prior) is not GammaCardinalityPrior or type(raw_limits) is not RawDrawLimits:
        raise ValueError("Gamma cardinality requires frozen prior and raw limits")
    if raw_limits.working_bytes < 2 * raw_limits.state_bytes + 8192:
        raise ValueError("Gamma cardinality snapshot and record budget exceeded")
    initial = snapshot_generator(rng, byte_limit=raw_limits.state_bytes)
    ledger = RawDrawLedger(limits=raw_limits)
    with ledger.transactions({"cardinality": rng}) as (streams, capture):
        stream = streams["cardinality"]
        unit = float(
            capture.draw(
                stream,
                owner=("gamma-cardinality",),
                role="count",
                distribution="gamma",
                shape=(),
                parameters=(("concentration", prior.shape),),
            )
        )
        value, count = prior.realize(unit)
        return SampledGammaCardinality(
            prior,
            unit,
            value,
            count,
            capture.freeze(),
            initial,
            snapshot_generator(stream, byte_limit=raw_limits.state_bytes),
            raw_limits,
        )
