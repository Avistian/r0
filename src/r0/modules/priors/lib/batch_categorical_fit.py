"""Atomic categorical fits on actual rows, with explicit population custody."""

from dataclasses import asdict, dataclass, replace

import numpy as np
from numpy.typing import NDArray

from r0.modules.priors.lib.categorical_converter_plans import CategoricalConverterPlan
from r0.modules.priors.lib.categorical_converter_realization import (
    CategoricalConverterRealization,
    fit_categorical_converter,
)
from r0.modules.priors.lib.causal_limits import CausalLimits
from r0.modules.priors.lib.generator_snapshot import GeneratorSnapshot, snapshot_generator
from r0.modules.priors.lib.joint_function_admission import function_record_cost
from r0.modules.priors.lib.joint_sampling_records import JointSamplingRecord, validate_name
from r0.modules.priors.lib.raw_draw_capture import RawDrawLedger
from r0.modules.priors.lib.raw_draw_records import RawDrawLimits, RawDrawRecord

_LIMITS = CausalLimits()
_RAW = RawDrawLimits()


@dataclass(frozen=True, slots=True)
class BatchCategoricalFit:
    realization: CategoricalConverterRealization
    decisions: JointSamplingRecord
    raw: tuple[RawDrawRecord, ...]
    initial: tuple[GeneratorSnapshot, ...]
    final: tuple[GeneratorSnapshot, ...]
    limits: CausalLimits
    raw_limits: RawDrawLimits
    version: str = "actual-batch-category-fit-v1"

    def validate_replay(self) -> None:
        from r0.modules.priors.lib.batch_categorical_decoding import batch_categorical_fit_from_dict

        batch_categorical_fit_from_dict(asdict(self), limits=self.limits)


def admit_batch_category(
    plan: CategoricalConverterPlan, decisions: JointSamplingRecord, limits: CausalLimits
) -> tuple[int, int]:
    if type(plan) is not CategoricalConverterPlan or type(decisions) is not JointSamplingRecord:
        raise ValueError("batch category fit requires a frozen plan and decisions")
    if type(limits) is not CausalLimits or not 1 <= plan.calibration_rows <= 20_000:
        raise ValueError("batch category fit requires bounded nonempty rows")
    if plan.width > min(limits.node_channels, limits.total_channels):
        raise ValueError("batch category width exceeds limits")
    metadata, storage = function_record_cost((plan, decisions), limits)
    numbers = 8 * plan.calibration_rows * plan.width + 256 * plan.width
    work = 128 * plan.calibration_rows * len(plan.vocabulary) * (plan.width + 8)
    if (
        metadata + numbers >= limits.parameters
        or storage + 128 * numbers + work >= limits.working_bytes
    ):
        raise ValueError("batch category aggregate fit budget exceeded before sampling")
    plan.validate(decisions)
    return metadata + numbers, storage + 128 * numbers + work


def fit_batch_categorical_converter(
    plan: CategoricalConverterPlan,
    decisions: JointSamplingRecord,
    values: NDArray[np.float64],
    *,
    name: str,
    start: int = 0,
    identity: str,
    raw_rng: np.random.Generator,
    calibration_rng: np.random.Generator,
    fit_rng: np.random.Generator,
    limits: CausalLimits = _LIMITS,
    raw_limits: RawDrawLimits = _RAW,
) -> BatchCategoricalFit:
    """Fit exactly these rows; nearest centers never come from substitute populations."""
    validate_name(identity, "batch identity")
    validate_name(name, "converter name")
    reserved, workspace = admit_batch_category(plan, decisions, limits)
    if type(start) is not int or not 0 <= start <= limits.total_channels - plan.width:
        raise ValueError("batch category channel offset exceeds limits")
    if (
        type(values) is not np.ndarray
        or values.dtype != np.float64
        or values.shape != (plan.calibration_rows, plan.width)
        or not np.isfinite(values).all()
    ):
        raise ValueError("batch category input must be finite float64 with exact planned geometry")
    if type(raw_limits) is not RawDrawLimits:
        raise ValueError("batch category requires frozen raw limits")
    raw_limits = replace(
        raw_limits,
        numbers=min(raw_limits.numbers, limits.parameters - reserved),
        working_bytes=min(raw_limits.working_bytes, limits.working_bytes - workspace),
    )
    capture = RawDrawLedger(limits=raw_limits)
    with capture.transactions({"raw": raw_rng, "calibration": calibration_rng, "fit": fit_rng}) as (
        streams,
        ledger,
    ):
        initial = tuple(
            snapshot_generator(s, byte_limit=raw_limits.state_bytes) for s in streams.values()
        )
        fitted = fit_categorical_converter(
            plan,
            decisions,
            name=name,
            start=start,
            values=values,
            identity=identity,
            streams=streams,
            capture=ledger,
            limits=limits,
            population="actual-batch",
        )
        result = BatchCategoricalFit(
            fitted,
            decisions,
            ledger.freeze(),
            initial,
            tuple(
                snapshot_generator(s, byte_limit=raw_limits.state_bytes) for s in streams.values()
            ),
            limits,
            raw_limits,
        )
        function_record_cost(result, limits)
        ledger.admit_limits(raw_limits)
        return result
