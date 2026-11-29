"""Literal marginal-transform equations and persisted observation composition."""

import math
from pathlib import Path

import numpy as np
import pytest
import torch

from r0.modules import generation as g
from r0.modules import priors as p
from r0.modules.priors.lib.generator_snapshot import snapshot_generator


@pytest.mark.parametrize("kind", ["sigmoid", "pareto-quantile", "kumaraswamy-cdf"])
def test_marginal_equations_and_deterministic_stream(kind: str) -> None:
    x = np.array([[0.0], [0.25], [0.5], [0.75]])
    params = {
        "sigmoid": (("slope", -2.0), ("shift", 1.0)),
        "pareto-quantile": (("shape", 2.0), ("scale", 3.0)),
        "kumaraswamy-cdf": (("a", 2.0), ("b", 3.0)),
    }[kind]
    expected: list[float] = []
    for value in (0.0, 0.25, 0.5, 0.75):
        if kind == "sigmoid":
            expected.append(1 / (1 + math.exp(2 * value - 1)))
        elif kind == "pareto-quantile":
            expected.append(3 / math.sqrt(1 - value))
        else:
            expected.append(1 - (1 - value**2) ** 3)
    result = p.draw_measurements(
        (p.MeasurementStage(kind, (0,), params),), x, rng=np.random.default_rng(30)
    )
    np.testing.assert_allclose(result.values[:, 0], expected, rtol=1e-14, atol=1e-14)
    assert result.initial == result.final


@pytest.mark.parametrize("engine", [np.random.PCG64, np.random.Philox, np.random.MT19937])
def test_beta_literal_oracle(engine: type[np.random.BitGenerator]) -> None:
    x = np.array([[-1.0], [0.0], [1.0]])
    oracle = np.random.Generator(engine(31))
    means = np.exp(-np.logaddexp(0, -x))
    expected = oracle.beta(3 * means, 3 * (1 - means))
    result = p.draw_measurements(
        (p.MeasurementStage("beta-sample", (0,), (("concentration", 3.0),)),),
        x,
        rng=np.random.Generator(engine(31)),
    )
    np.testing.assert_array_equal(result.values, expected)
    assert result.final == snapshot_generator(oracle)


@pytest.mark.parametrize(
    ("kind", "value"),
    [("pareto-quantile", 1.0), ("kumaraswamy-cdf", -0.1), ("beta-sample", 1000.0)],
)
def test_marginal_late_failure_rolls_back(kind: str, value: float) -> None:
    rng = np.random.default_rng(13)
    before = snapshot_generator(rng)
    with pytest.raises(ValueError, match="inputs|shapes"):
        p.draw_measurements(
            (p.MeasurementStage("gaussian-noise", (0,)), p.MeasurementStage(kind, (1,))),
            np.array([[0.0, value]]),
            rng=rng,
        )
    assert snapshot_generator(rng) == before


def test_bounded_extreme_and_endpoint_values() -> None:
    for kind, values in (("sigmoid", [-1000.0, 1000.0]), ("kumaraswamy-cdf", [0.0, 1.0])):
        result = p.draw_measurements(
            (p.MeasurementStage(kind, (0,)),),
            np.array(values)[:, None],
            rng=np.random.default_rng(0),
        )
        np.testing.assert_array_equal(result.values[:, 0], [0.0, 1.0])


def test_marginals_quantile_mask_archive_resume(tmp_path: Path) -> None:
    request = g.RunRequest(
        p.LinearRecipe(rows=16, context_rows=8, features=4, signal_features=4, active_features=2),
        seed=31,
        count=1,
        group_size=1,
        max_seconds=60,
        max_bytes=8_000_000,
        observation=g.ObservationRequest(
            p.MissingnessPlan("mcar", (0,), probability=0.1),
            quantiles=(
                p.QuantileColumnSpec(0, "quantile-uniform"),
                p.QuantileColumnSpec(1, "quantile-uniform"),
            ),
            measurements=(
                p.MeasurementStage("clip", (0,), (("lower", 0.0), ("upper", 0.99))),
                p.MeasurementStage("pareto-quantile", (0,)),
                p.MeasurementStage("kumaraswamy-cdf", (1,), (("a", 2.0), ("b", 3.0))),
                p.MeasurementStage("beta-sample", (2,)),
                p.MeasurementStage("sigmoid", (3,)),
            ),
        ),
    )
    result = g.run_guarded(request, tmp_path)
    assert result.returncode == 0, result.stderr
    task = next(g.load_group(next(tmp_path.rglob("data-*.zip"))))
    assert bool(torch.all((task.inputs[:, 1:] >= 0) & (task.inputs[:, 1:] <= 1)))
    original = p.restore_observation_source(task)
    expected = p.generate_task(request.recipe, seed=31, task_id=0)
    torch.testing.assert_close(original.inputs, expected.inputs, rtol=0, atol=0)
    resumed = g.run_guarded(request, tmp_path)
    assert resumed.summary is not None
    assert resumed.summary["generated"] == 0
