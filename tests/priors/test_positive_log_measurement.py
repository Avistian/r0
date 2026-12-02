"""Literal positive-domain log measurement and transactional refusals."""

import copy
import math
from pathlib import Path

import numpy as np
import pytest
import torch

from r0.modules import generation as g
from r0.modules import priors as p


def test_literal_log_matches_scalar_and_does_not_consume_rng() -> None:
    values = (np.nextafter(0.0, 1.0), 0.125, 1.0, 2.0, 1e100)
    x = np.array([[v, -9.0] for v in values])
    result = p.draw_measurements(
        (p.MeasurementStage("log", (0,)),), x, rng=np.random.default_rng(42)
    )
    np.testing.assert_allclose(result.values[:, 0], [math.log(v) for v in values], rtol=1e-14)
    np.testing.assert_array_equal(result.values[:, 1], x[:, 1])
    assert result.initial == result.final


@pytest.mark.parametrize("value", [0.0, -0.0, -1.0, float("nan"), float("inf")])
def test_log_refuses_invalid_domain_without_advancing_rng(value: float) -> None:
    rng = np.random.default_rng(42)
    before = copy.deepcopy(rng.bit_generator.state)
    with pytest.raises(ValueError, match="positive|finite"):
        p.draw_measurements(
            (p.MeasurementStage("gaussian-noise", (1,)), p.MeasurementStage("log", (0,))),
            np.array([[value, 1.0]]),
            rng=rng,
        )
    assert rng.bit_generator.state == before


def test_log_measurement_observation_archive_retains_source(tmp_path: Path) -> None:
    source = p.generate_task(
        p.LinearRecipe(rows=16, context_rows=8, features=2, signal_features=2, active_features=2),
        seed=3,
        task_id=7,
    )
    observed = p.observe_missingness(
        source,
        p.MissingnessPlan("mcar", (0,), probability=0),
        seed=5,
        measurements=(p.MeasurementStage("exp", (0,)), p.MeasurementStage("log", (0,))),
    )
    np.testing.assert_allclose(observed.inputs, source.inputs, atol=1e-14, rtol=1e-14)
    assert torch.equal(observed.targets, source.targets)
    path = tmp_path / "log.zip"
    g.save_group(path, [(7, observed)], max_bytes=8_000_000)
    restored = next(g.load_group(path))
    assert torch.equal(restored.inputs, observed.inputs)
    assert p.restore_observation_source(restored).episode() == source.episode()
