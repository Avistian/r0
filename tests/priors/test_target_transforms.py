"""Regression target maps follow literal formulas without fitting label statistics."""

import json
from dataclasses import asdict, replace
from typing import Any

import numpy as np
import pytest

from r0.modules import priors as p


@pytest.mark.parametrize(
    ("kind", "parameters", "expected"),
    [
        ("affine", (("scale", 2.0), ("shift", 1.0)), [-3.0, 0.0, 1.0, 2.0, 5.0]),
        ("signed-power", (("power", 2.0),), [-4.0, -0.25, 0.0, 0.25, 4.0]),
        ("signed-log1p", (), [-np.log(3), -np.log(1.5), 0.0, np.log(1.5), np.log(3)]),
        ("tanh", (), np.tanh([-2.0, -0.5, 0.0, 0.5, 2.0]).tolist()),
        ("sin", (), np.sin([-2.0, -0.5, 0.0, 0.5, 2.0]).tolist()),
        ("exp", (), np.exp([-2.0, -0.5, 0.0, 0.5, 2.0]).tolist()),
        ("clip", (("lower", -1.0), ("upper", 1.0)), [-1.0, -0.5, 0.0, 0.5, 1.0]),
        ("round", (("step", 1.0),), [-2.0, 0.0, 0.0, 0.0, 2.0]),
    ],
)
def test_maps_match_formula_and_preserve_source(
    kind: str, parameters: Any, expected: list[float]
) -> None:
    source = np.array([-2.0, -0.5, 0.0, 0.5, 2.0], dtype=np.float64)
    plan = p.TargetTransformPlan(
        (p.MeasurementStage(kind, (0,), parameters),),
        source_units="m",
        observed_units="transformed-m",
    )
    before = source.copy()
    actual = p.apply_target_transform(plan, source, task_type="regression")
    np.testing.assert_allclose(actual, expected, atol=1e-15)
    np.testing.assert_array_equal(source, before)
    assert not np.shares_memory(actual, source)
    assert p.target_transform_from_dict(json.loads(json.dumps(asdict(plan)))) == plan


def test_order_and_row_locality_without_label_fit() -> None:
    affine = p.MeasurementStage("affine", (0,), (("shift", 1.0),))
    square = p.MeasurementStage("signed-power", (0,), (("power", 2.0),))
    plan = p.TargetTransformPlan((affine, square))
    x = np.array([-2.0, 0.0, 3.0])
    np.testing.assert_array_equal(
        p.apply_target_transform(plan, x, task_type="regression"), [-1.0, 1.0, 16.0]
    )
    reversed_plan = replace(plan, stages=(square, affine))
    np.testing.assert_array_equal(
        p.apply_target_transform(reversed_plan, x, task_type="regression"), [-3.0, 1.0, 10.0]
    )
    altered = np.array([-2.0, 0.0, 999.0])
    np.testing.assert_array_equal(
        p.apply_target_transform(plan, altered, task_type="regression")[:2], [-1.0, 1.0]
    )


def test_reject_classification_noise_invalid_geometry_and_resource_limits() -> None:
    plan = p.TargetTransformPlan((p.MeasurementStage("affine", (0,)),))
    with pytest.raises(ValueError, match="regression"):
        p.apply_target_transform(plan, np.array([0.0, 1.0]), task_type="binary")
    for stage in (p.MeasurementStage("gaussian-noise", (0,)), p.MeasurementStage("affine", (1,))):
        with pytest.raises(ValueError, match="deterministic"):
            p.TargetTransformPlan((stage,))
    with pytest.raises(ValueError, match="float64"):
        p.apply_target_transform(plan, np.array([1, 2]), task_type="regression")
    with pytest.raises(p.GenerationResourceError):
        p.apply_target_transform(
            plan, np.ones(16), task_type="regression", limits=p.CausalLimits(working_bytes=100)
        )
    with pytest.raises(ValueError, match="nonfinite"):
        p.apply_target_transform(
            p.TargetTransformPlan((p.MeasurementStage("exp", (0,)),)),
            np.array([1000.0]),
            task_type="regression",
        )


def test_plan_strict_decoding_and_units() -> None:
    plan = p.TargetTransformPlan((p.MeasurementStage("round", (0,)),))
    raw = asdict(plan)
    with pytest.raises(ValueError, match="fields"):
        p.target_transform_from_dict({**raw, "unknown": 1})
    with pytest.raises(ValueError, match="units"):
        replace(plan, source_units="")
    with pytest.raises(ValueError, match="deterministic"):
        replace(plan, stages=())
