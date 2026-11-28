"""Exponential heteroscedasticity is distinct from additive-linear amplitude."""

import math
from pathlib import Path

import numpy as np
import pytest
import torch

from r0.modules import generation as g
from r0.modules import priors as p
from r0.modules.priors.lib.generator_snapshot import snapshot_generator


@pytest.mark.parametrize("slope", [-0.75, 0.0, 0.75])
@pytest.mark.parametrize("engine", [np.random.PCG64, np.random.Philox, np.random.MT19937])
def test_literal_exponential_noise_and_rng(
    slope: float, engine: type[np.random.BitGenerator]
) -> None:
    values = np.array([[-2.0, 0.0], [0.0, 1.0], [2.0, -1.0]])
    oracle = np.random.Generator(engine(41))
    noise = oracle.normal(size=values.shape)
    expected = np.array(
        [
            [
                float(x) + 0.5 * math.exp(slope * abs(float(x))) * float(e)
                for x, e in zip(row, error, strict=True)
            ]
            for row, error in zip(values, noise, strict=True)
        ]
    )
    result = p.draw_measurements(
        (
            p.MeasurementStage(
                "exponential-heteroscedastic-noise", (0, 1), (("scale", 0.5), ("slope", slope))
            ),
        ),
        values,
        rng=np.random.Generator(engine(41)),
    )
    np.testing.assert_allclose(result.values, expected, rtol=1e-14, atol=1e-14)
    assert result.final == snapshot_generator(oracle)
    np.testing.assert_array_equal(
        p.draw_measurements(result.stages, values, rng=result.initial.restore()).values,
        result.values,
    )


def test_zero_scale_still_draws_and_overflow_rolls_back() -> None:
    values = np.ones((3, 1), dtype=np.float64)
    rng = np.random.default_rng(31)
    oracle = np.random.default_rng(31)
    oracle.normal(size=values.shape)
    result = p.draw_measurements(
        (p.MeasurementStage("exponential-heteroscedastic-noise", (0,), (("scale", 0.0),)),),
        values,
        rng=rng,
    )
    np.testing.assert_array_equal(result.values, values)
    assert snapshot_generator(rng) == snapshot_generator(oracle)
    before = snapshot_generator(rng)
    with pytest.raises(ValueError, match="nonfinite"):
        p.draw_measurements(
            (
                p.MeasurementStage("gaussian-noise", (0,)),
                p.MeasurementStage("exponential-heteroscedastic-noise", (1,)),
            ),
            np.array([[0.0, 1000.0]]),
            rng=rng,
        )
    assert snapshot_generator(rng) == before


def test_support_standardized_noise_archive_resume(tmp_path: Path) -> None:
    request = g.RunRequest(
        p.LinearRecipe(rows=16, context_rows=8, features=2, signal_features=2, active_features=2),
        seed=31,
        count=1,
        group_size=1,
        max_seconds=60,
        max_bytes=8_000_000,
        observation=g.ObservationRequest(
            p.MissingnessPlan("mcar", (0,), probability=0.1),
            moments=(p.SupportMomentSpec(0, clip_sigma=3.0),),
            measurements=(
                p.MeasurementStage(
                    "exponential-heteroscedastic-noise", (0,), (("scale", 0.1), ("slope", 0.5))
                ),
            ),
        ),
    )
    result = g.run_guarded(request, tmp_path)
    assert result.returncode == 0, result.stderr
    task = next(g.load_group(next(tmp_path.rglob("data-*.zip"))))
    source = p.restore_observation_source(task)
    expected = p.generate_task(request.recipe, seed=31, task_id=0)
    torch.testing.assert_close(source.inputs, expected.inputs, rtol=0, atol=0)
    resumed = g.run_guarded(request, tmp_path)
    assert resumed.summary is not None
    assert resumed.summary["generated"] == 0
