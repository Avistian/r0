"""Explicit actual-batch numerical pipeline fitting with replay and atomic streams."""

import json
from dataclasses import asdict, dataclass, replace
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray

from r0.modules.priors.lib.causal_limits import CausalLimits
from r0.modules.priors.lib.function_metadata import admit_function_metadata
from r0.modules.priors.lib.functional_causal_decoding import functional_record
from r0.modules.priors.lib.generator_snapshot import GeneratorSnapshot, snapshot_generator
from r0.modules.priors.lib.joint_converter_plans import joint_converter_plan_from_dict
from r0.modules.priors.lib.joint_function_admission import function_record_cost
from r0.modules.priors.lib.joint_function_calibration import FunctionCalibrationSample
from r0.modules.priors.lib.joint_pipeline_decoding import pipeline_prior_from_dict
from r0.modules.priors.lib.joint_pipeline_plans import JointPipelinePlan, JointPipelinePrior
from r0.modules.priors.lib.joint_pipeline_realization import fit_pipeline_population
from r0.modules.priors.lib.joint_sampling_records import (
    JointSamplingRecord,
    joint_sampling_from_dict,
    validate_name,
)
from r0.modules.priors.lib.joint_weight_plans import joint_weight_plan_from_dict
from r0.modules.priors.lib.node_pipeline import CausalNodePipeline
from r0.modules.priors.lib.raw_draw_capture import RawDrawLedger
from r0.modules.priors.lib.raw_draw_records import RawDrawLimits, RawDrawRecord
from r0.modules.priors.lib.weight_vectors import WeightVector

_LIMITS = CausalLimits()
_RAW = RawDrawLimits()


@dataclass(frozen=True, slots=True)
class BatchPipelineFit:
    """First-fit batch custody; this is not an independent calibration receipt."""

    plan: JointPipelinePlan
    decisions: JointSamplingRecord
    calibration: FunctionCalibrationSample
    weights: WeightVector | None
    pipeline: CausalNodePipeline
    raw: tuple[RawDrawRecord, ...]
    initial: tuple[GeneratorSnapshot, ...]
    final: tuple[GeneratorSnapshot, ...]
    limits: CausalLimits
    raw_limits: RawDrawLimits
    version: str = "actual-batch-node-pipeline-fit-v1"

    def validate_replay(self) -> None:
        batch_pipeline_fit_from_dict(asdict(self), limits=self.limits)


def _admit(
    plan: JointPipelinePlan, decisions: JointSamplingRecord, rows: int, limits: CausalLimits
) -> tuple[int, int]:
    if type(plan) is not JointPipelinePlan or type(decisions) is not JointSamplingRecord:
        raise ValueError("batch pipeline requires its numerical plan and named decisions")
    if type(plan.prior) is not JointPipelinePrior:
        raise ValueError("batch pipeline fit requires the numerical source prior")
    if type(limits) is not CausalLimits or not 1 <= rows <= 20_000:
        raise ValueError("batch pipeline requires bounded nonempty rows and frozen limits")
    if plan.width > limits.node_channels or plan.width > limits.total_channels:
        raise ValueError("batch pipeline width exceeds channel limits")
    metadata, storage = function_record_cost((plan, decisions), limits)
    # Retained input, calibration transforms, values and staging/replay copies.
    numbers = 8 * rows * plan.width + 256 * plan.width
    if metadata + numbers > limits.parameters or storage + 128 * numbers > limits.working_bytes:
        raise ValueError("batch pipeline aggregate fit budget exceeded before sampling")
    plan.validate(decisions)
    return metadata + numbers, storage + 128 * numbers


def fit_batch_node_pipeline(
    plan: JointPipelinePlan,
    decisions: JointSamplingRecord,
    values: NDArray[np.float64],
    *,
    identity: str,
    raw_rng: np.random.Generator,
    fit_rng: np.random.Generator,
    limits: CausalLimits = _LIMITS,
    raw_limits: RawDrawLimits = _RAW,
) -> BatchPipelineFit:
    """Fit on exactly the supplied matrix, without synthesizing or padding rows.

    The caller retains the source's named scope when planning this node. This
    operation fits preprocessing/converters only: it neither emits structural
    noise nor implements subsequent-pass parameter redraw or whole-graph fitting.
    """
    validate_name(identity, "batch identity")
    if type(values) is not np.ndarray or values.ndim != 2 or values.dtype != np.float64:
        raise ValueError("batch pipeline input must be a float64 matrix")
    reserved, reserved_bytes = _admit(plan, decisions, len(values), limits)
    if values.shape[1] != plan.width or not np.isfinite(values).all():
        raise ValueError("batch pipeline input must be finite and match planned width")
    if type(raw_limits) is not RawDrawLimits:
        raise ValueError("batch pipeline requires frozen raw limits")
    raw_limits = replace(
        raw_limits,
        numbers=min(raw_limits.numbers, limits.parameters - reserved),
        working_bytes=min(raw_limits.working_bytes, limits.working_bytes - reserved_bytes),
    )
    capture = RawDrawLedger(limits=raw_limits)
    with capture.transactions({"raw": raw_rng, "fit": fit_rng}) as (streams, ledger):
        initial = tuple(
            snapshot_generator(streams[key], byte_limit=raw_limits.state_bytes)
            for key in ("raw", "fit")
        )
        fitted = fit_pipeline_population(
            plan,
            decisions,
            torch.tensor(values, dtype=torch.float64),
            identity=identity,
            streams=streams,
            capture=ledger,
            limits=limits,
            raw_start=0,
        )
        result = BatchPipelineFit(
            plan,
            decisions,
            fitted.calibration,
            fitted.weights,
            fitted.pipeline,
            ledger.freeze(),
            initial,
            tuple(
                snapshot_generator(streams[key], byte_limit=raw_limits.state_bytes)
                for key in ("raw", "fit")
            ),
            limits,
            raw_limits,
        )
        # Charge all retained draws and snapshots together before publishing streams.
        function_record_cost(result, limits)
        ledger.admit_limits(raw_limits)
        return result


def _decode_batch_pipeline_fit(
    data: dict[str, Any], *, limits: CausalLimits = _LIMITS
) -> BatchPipelineFit:
    """Admit metadata, rebuild from actual rows, then compare the entire receipt."""
    admit_function_metadata(data, limits)
    fields = functional_record(data, BatchPipelineFit)
    if fields.get("version") != "actual-batch-node-pipeline-fit-v1":
        raise ValueError("unsupported batch pipeline fit version")
    declared = CausalLimits(**fields["limits"])
    if any(getattr(declared, name) > getattr(limits, name) for name in asdict(limits)):
        raise ValueError("batch pipeline declared limits exceed caller limits")
    admit_function_metadata(data, declared)
    raw_limits = RawDrawLimits(**fields["raw_limits"])
    decisions = joint_sampling_from_dict(fields["decisions"])
    plan_data = dict(fields["plan"])
    plan_data["operation"] = tuple(plan_data["operation"])
    plan_data["prior"] = pipeline_prior_from_dict(plan_data["prior"])
    plan_data["weights"] = (
        joint_weight_plan_from_dict(plan_data["weights"], decisions=decisions)
        if plan_data["weights"] is not None
        else None
    )
    plan_data["converters"] = tuple(
        joint_converter_plan_from_dict(item, decisions=decisions)
        for item in plan_data["converters"]
    )
    plan = JointPipelinePlan(**plan_data)
    sample = fields["calibration"]["sample"]
    _admit(plan, decisions, len(sample), declared)
    if len(fields["initial"]) != 2 or len(fields["final"]) != 2:
        raise ValueError("batch pipeline requires exactly two stream snapshots")
    # Array geometry is checked before restoring any supplied RNG state.
    if any(type(row) not in (tuple, list) or len(row) != plan.width for row in sample):
        raise ValueError("batch pipeline retained matrix width differs")
    values = np.asarray(sample, dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError("batch pipeline retained matrix must be finite")
    FunctionCalibrationSample(
        tuple(tuple(float(v) for v in row) for row in values),
        fields["calibration"]["identity"],
        fields["calibration"]["digest"],
        fields["calibration"]["version"],
    )
    initial = tuple(GeneratorSnapshot(**item) for item in fields["initial"])
    replay = fit_batch_node_pipeline(
        plan,
        decisions,
        values,
        identity=fields["calibration"]["identity"],
        raw_rng=initial[0].restore(byte_limit=raw_limits.state_bytes),
        fit_rng=initial[1].restore(byte_limit=raw_limits.state_bytes),
        limits=declared,
        raw_limits=raw_limits,
    )
    if json.dumps(asdict(replay), sort_keys=True) != json.dumps(data, sort_keys=True):
        raise ValueError("batch pipeline differs from complete fit replay")
    return replay


def batch_pipeline_fit_from_dict(
    data: dict[str, Any], *, limits: CausalLimits = _LIMITS
) -> BatchPipelineFit:
    """Decode a bounded complete fit receipt without trusting its derived values."""
    try:
        return _decode_batch_pipeline_fit(data, limits=limits)
    except (KeyError, TypeError, RecursionError, OverflowError) as error:
        raise ValueError("malformed batch pipeline fit receipt") from error
