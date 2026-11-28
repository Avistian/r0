"""Count draw laws, failure rollback and typed observation/archive composition."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from r0.modules import generation as g
from r0.modules import priors as p
from r0.modules.priors.lib.generator_snapshot import snapshot_generator


@pytest.mark.parametrize("kind", ["poisson-count", "negative-binomial-count"])
@pytest.mark.parametrize("engine", [np.random.PCG64, np.random.Philox, np.random.MT19937])
def test_count_law_and_rng_replay(kind: str, engine: type[np.random.BitGenerator]) -> None:
    values = np.array([[-2.0, 1.0], [0.0, 2.0], [2.0, 3.0]])
    parameters = (("slope", -0.5), ("shift", 0.25))
    if kind == "negative-binomial-count":
        parameters += (("dispersion", 2.5),)
    stage = p.MeasurementStage(kind, (0,), parameters)
    oracle = np.random.Generator(engine(91))
    means = np.exp(-0.5 * values[:, :1] + 0.25)
    expected = (
        oracle.poisson(means)
        if kind == "poisson-count"
        else oracle.negative_binomial(2.5, 1 / (1 + means / 2.5))
    )
    result = p.draw_measurements((stage,), values, rng=np.random.Generator(engine(91)))
    np.testing.assert_array_equal(result.values[:, :1], expected)
    np.testing.assert_array_equal(result.values[:, 1], values[:, 1])
    assert result.final == snapshot_generator(oracle)
    np.testing.assert_array_equal(
        p.draw_measurements((stage,), values, rng=result.initial.restore()).values, result.values
    )


@pytest.mark.parametrize("value", [-1000.0, 1000.0, 20.0])
def test_count_late_failure_rolls_back_all_draws(value: float) -> None:
    rng = np.random.default_rng(17)
    before = snapshot_generator(rng)
    stages = (p.MeasurementStage("gaussian-noise", (0,)), p.MeasurementStage("poisson-count", (1,)))
    with pytest.raises(ValueError, match="rate"):
        p.draw_measurements(stages, np.array([[0.0, value]]), rng=rng)
    assert snapshot_generator(rng) == before


@pytest.mark.parametrize("kind", ["poisson-count", "negative-binomial-count"])
def test_count_typed_observation_archive_and_resume(kind: str, tmp_path: Path) -> None:
    request = g.RunRequest(
        p.LinearRecipe(rows=16, context_rows=8, features=2, signal_features=2, active_features=2),
        seed=31,
        count=1,
        group_size=1,
        max_seconds=60,
        max_bytes=8_000_000,
        observation=g.ObservationRequest(
            p.MissingnessPlan("mcar", (0,), probability=0.25),
            measurements=(p.MeasurementStage(kind, (0,)),),
            encodings=(p.ColumnEncoding(0, "count"),),
        ),
    )
    result = g.run_guarded(request, tmp_path)
    assert result.returncode == 0, result.stderr
    task = next(g.load_group(next(tmp_path.rglob("data-*.zip"))))
    assert task.feature_schema[0].kind == "count"
    assert task.missing_mask is not None
    counts = task.inputs[~task.missing_mask[:, 0], 0]
    assert bool(torch.all((counts >= 0) & (counts == counts.floor())))
    original = p.restore_observation_source(task)
    expected = p.generate_task(request.recipe, seed=31, task_id=0)
    torch.testing.assert_close(original.inputs, expected.inputs, rtol=0, atol=0)
    resumed = g.run_guarded(request, tmp_path)
    assert resumed.summary is not None
    assert resumed.summary["generated"] == 0
    with pytest.raises(ValueError, match="observation values or mask"):
        p.restore_observation_source(replace(task, inputs=task.inputs + 1))


@pytest.mark.parametrize("dispersion", [0.0, -1.0, float("inf")])
def test_invalid_count_dispersion(dispersion: float) -> None:
    with pytest.raises(ValueError, match="measurement"):
        p.MeasurementStage("negative-binomial-count", (0,), (("dispersion", dispersion),))


def test_rounded_negative_binomial_probability_rolls_back() -> None:
    rng = np.random.default_rng(17)
    before = snapshot_generator(rng)
    stages = (
        p.MeasurementStage("gaussian-noise", (0,)),
        p.MeasurementStage("negative-binomial-count", (1,), (("dispersion", 1e308),)),
    )
    with pytest.raises(ValueError, match="probability rounded"):
        p.draw_measurements(stages, np.zeros((2, 2)), rng=rng)
    assert snapshot_generator(rng) == before
