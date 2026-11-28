"""Bounded replay decoding for categorical converters fitted on actual rows."""

from dataclasses import asdict
from typing import Any

import numpy as np

from r0.modules.priors.lib.batch_categorical_fit import (
    BatchCategoricalFit,
    admit_batch_category,
    fit_batch_categorical_converter,
)
from r0.modules.priors.lib.categorical_converter_plans import (
    CategoricalConverterPlan,
    CategoricalConverterPrior,
)
from r0.modules.priors.lib.causal_limits import CausalLimits
from r0.modules.priors.lib.converted_graph_decoding import root_prior
from r0.modules.priors.lib.function_metadata import admit_function_metadata
from r0.modules.priors.lib.functional_causal_decoding import functional_record
from r0.modules.priors.lib.generator_snapshot import GeneratorSnapshot
from r0.modules.priors.lib.joint_function_calibration import FunctionCalibrationSample
from r0.modules.priors.lib.joint_function_decoding import joint_function_plan_from_dict
from r0.modules.priors.lib.joint_root_decoding import joint_root_plan_from_dict
from r0.modules.priors.lib.joint_sampling_records import joint_sampling_from_dict
from r0.modules.priors.lib.joint_weight_plans import joint_weight_plan_from_dict
from r0.modules.priors.lib.raw_draw_records import RawDrawLimits
from r0.modules.priors.lib.sampled_graph_decoding import (
    construction_matches,
    decode_joint_function_prior,
)

_LIMITS = CausalLimits()


def _decode(data: dict[str, Any], limits: CausalLimits) -> BatchCategoricalFit:
    admit_function_metadata(data, limits)
    fields = functional_record(data, BatchCategoricalFit)
    if fields.get("version") != "actual-batch-category-fit-v1":
        raise ValueError("unsupported batch categorical fit version")
    declared = CausalLimits(**fields["limits"])
    if any(getattr(declared, name) > getattr(limits, name) for name in asdict(limits)):
        raise ValueError("batch category declared limits exceed caller limits")
    admit_function_metadata(data, declared)
    raw_limits = RawDrawLimits(**fields["raw_limits"])
    decisions = joint_sampling_from_dict(fields["decisions"])
    realization = fields["realization"]
    plan_data = functional_record(realization["plan"], CategoricalConverterPlan)
    prior = functional_record(plan_data["prior"], CategoricalConverterPrior)
    prior["modes"] = tuple(prior["modes"])
    prior["function"] = decode_joint_function_prior(prior["function"])
    prior["embeddings"] = root_prior(prior["embeddings"])
    plan_data["prior"] = CategoricalConverterPrior(**prior)
    plan_data["operation"] = tuple(plan_data["operation"])
    plan_data["vocabulary"] = tuple(plan_data["vocabulary"])
    plan_data["embeddings"] = (
        None
        if plan_data["embeddings"] is None
        else joint_root_plan_from_dict(
            plan_data["embeddings"], decisions=decisions, limits=declared
        )
    )
    plan_data["weights"] = (
        None
        if plan_data["weights"] is None
        else joint_weight_plan_from_dict(plan_data["weights"], decisions=decisions)
    )
    plan_data["function"] = (
        None
        if plan_data["function"] is None
        else joint_function_plan_from_dict(
            plan_data["function"], decisions=decisions, limits=declared
        )
    )
    plan = CategoricalConverterPlan(**plan_data)
    admit_batch_category(plan, decisions, declared)
    sample = realization["calibration"]["sample"]
    if len(sample) != plan.calibration_rows or any(
        type(row) not in (tuple, list) or len(row) != plan.width for row in sample
    ):
        raise ValueError("batch category retained population geometry differs")
    values = np.asarray(sample, dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError("batch category retained population must be finite")
    FunctionCalibrationSample(
        tuple(tuple(float(v) for v in row) for row in values),
        realization["calibration"]["identity"],
        realization["calibration"]["digest"],
        realization["calibration"]["version"],
    )
    if len(fields["initial"]) != 3 or len(fields["final"]) != 3:
        raise ValueError("batch category requires three stream snapshots")
    initial = tuple(GeneratorSnapshot(**item) for item in fields["initial"])
    replay = fit_batch_categorical_converter(
        plan,
        decisions,
        values,
        name=realization["converter"]["name"],
        start=realization["converter"]["start"],
        identity=realization["calibration"]["identity"],
        raw_rng=initial[0].restore(byte_limit=raw_limits.state_bytes),
        calibration_rng=initial[1].restore(byte_limit=raw_limits.state_bytes),
        fit_rng=initial[2].restore(byte_limit=raw_limits.state_bytes),
        limits=declared,
        raw_limits=raw_limits,
    )
    if not construction_matches(replay, data):
        raise ValueError("batch category differs from complete fit replay")
    return replay


def batch_categorical_fit_from_dict(
    data: dict[str, Any], *, limits: CausalLimits = _LIMITS
) -> BatchCategoricalFit:
    try:
        return _decode(data, limits)
    except (KeyError, TypeError, RecursionError, OverflowError) as error:
        raise ValueError("malformed batch categorical fit") from error
