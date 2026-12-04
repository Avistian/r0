"""Finite-input overflow retains numerical reasons without changing validation."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from r0.modules import generation as g
from r0.modules import priors as p
from r0.modules.generation.lib.failures import failure_bucket


def test_query_shift_computed_overflow_is_numerical() -> None:
    with pytest.raises(p.NumericalGenerationError, match="query shift output"):
        p.apply_query_shifts(
            (p.QueryShiftSpec(0, multiplier=1e308, coordinates="raw"),),
            torch.tensor([[0.0], [2.0]], dtype=torch.float64),
            torch.tensor([0]),
            torch.tensor([1]),
        )


@pytest.mark.parametrize("kind", ["gaussian", "laplace", "student-t"])
def test_target_noise_computed_overflow_is_numerical(kind: str) -> None:
    rng = np.random.default_rng(31)
    before = json.dumps(rng.bit_generator.state, sort_keys=True)
    with pytest.raises(p.NumericalGenerationError, match="nonfinite observed targets"):
        p.draw_target_noise(
            p.TargetNoisePlan(kind, scale=1e308, heteroscedasticity=1e308),
            np.array([2.0, 3.0]),
            classes=0,
            probabilities=None,
            rng=rng,
        )
    # Failed arithmetic must not commit the transaction's random draws.
    assert json.dumps(rng.bit_generator.state, sort_keys=True) == before


def test_nonfinite_caller_values_remain_plain_validation_errors() -> None:
    with pytest.raises(ValueError, match="finite inputs") as shifted:
        p.apply_query_shifts(
            (p.QueryShiftSpec(0, coordinates="raw"),),
            torch.tensor([[0.0], [float("inf")]], dtype=torch.float64),
            torch.tensor([0]),
            torch.tensor([1]),
        )
    assert type(shifted.value) is ValueError
    with pytest.raises(ValueError, match="encoding differ") as noisy:
        p.draw_target_noise(
            p.TargetNoisePlan("gaussian"),
            np.array([0.0, float("inf")]),
            classes=0,
            probabilities=None,
            rng=np.random.default_rng(31),
        )
    assert type(noisy.value) is ValueError


@pytest.mark.parametrize("kind", ["query-shift", "target-noise"])
def test_real_observation_overflow_is_durable_and_not_retried(tmp_path: Path, kind: str) -> None:
    observation = g.ObservationRequest(
        p.MissingnessPlan("mcar", (0,), probability=0),
        measurements=(p.MeasurementStage("affine", (0,), (("scale", 0.0), ("shift", 2.0))),),
        query_shifts=(p.QueryShiftSpec(0, multiplier=1e308, coordinates="raw"),)
        if kind == "query-shift"
        else (),
        target_noise=p.TargetNoisePlan("gaussian", scale=1e308, heteroscedasticity=1e308)
        if kind == "target-noise"
        else None,
    )
    request = g.RunRequest(
        p.LinearRecipe(rows=16, context_rows=8),
        seed=31,
        count=1,
        group_size=1,
        max_seconds=30,
        max_bytes=8_000_000,
        observation=observation,
    )
    result = g.run_generation(request, tmp_path)
    assert result.failed == 1
    log = next(tmp_path.rglob("failures-*.jsonl"))
    event = json.loads(log.read_text())
    assert event["failure_version"] == "generation-failure-v3"
    assert event["exception_type"] == "NumericalGenerationError"
    assert failure_bucket(event) == "observation:numerical-nonfinite"
    before = log.read_bytes()
    resumed = g.run_generation(request, tmp_path)
    assert resumed.failed == 1
    assert log.read_bytes() == before
