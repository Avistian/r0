"""Independent geometry oracle validates assumptions and detects incorrect native covariance."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray

from r0.modules import priors as p


def geometry():
    path = Path(__file__).resolve().parents[1] / "scripts/diagnose_gp_lengthscale/geometry.py"
    spec = importlib.util.spec_from_file_location("gp_readiness_geometry", path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_known_gaussian_expectation_and_effective_rank_controls():
    oracle = geometry()
    assert oracle.expected_cross_row(2, 1) == pytest.approx(1 / 3)
    assert oracle.expected_cross_row(32, 1) == pytest.approx(3**-16)
    assert oracle.participation(np.eye(7)) == pytest.approx(7)
    assert oracle.participation(np.ones((7, 7))) == pytest.approx(1)
    assert oracle.participation(np.zeros((7, 7))) is None


def test_geometry_rejects_wrong_native_kernel_and_non_gaussian_assumptions(
    monkeypatch: pytest.MonkeyPatch,
):
    oracle = geometry()
    task = p.LinearRecipe(
        rows=32, context_rows=24, features=2, signal_features=2, active_features=2
    )
    generated = p.generate_task(
        p.GaussianProcessRecipe(task=task, calibration_rows=32), seed=3, task_id=1
    )
    assert oracle.inspect(generated, 1)[0]["native_kernel_max_error"] < 1e-12

    def wrong(
        support: NDArray[np.float64], kernels: object, combine: str
    ) -> tuple[NDArray[np.float64], list[dict[str, object]]]:
        return np.ones((len(support), len(support))), []

    monkeypatch.setattr(oracle, "kernel_covariance", wrong)
    with pytest.raises(AssertionError, match="independent formula"):
        oracle.inspect(generated, 1)
    uniform = p.generate_task(
        p.GaussianProcessRecipe(
            task=task, inputs=p.InputDistribution(distribution="uniform"), calibration_rows=32
        ),
        seed=3,
        task_id=1,
    )
    with pytest.raises(ValueError, match="standard-Gaussian"):
        oracle.inspect(uniform, 1)
