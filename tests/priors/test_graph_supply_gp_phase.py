"""An independent dense oracle for both large exact Gaussian process paths."""

import json
import math

import numpy as np
import pytest
import torch

from r0.modules import priors


def _recipe(mode: str, frequency: float, fp32: bool) -> priors.GaussianProcessRecipe:
    return priors.GaussianProcessRecipe(
        task=priors.LinearRecipe(
            rows=265,
            context_rows=192,
            features=1,
            signal_features=1,
            active_features=1,
            version="linear-fp32-v1" if fp32 else "linear-v1",
        ),
        calibration_rows=37,
        combine=mode,
        kernels=(
            priors.StationaryKernel(length_scale=0.125),
            priors.SpectralKernel(frequencies=(frequency,), length_scale=0.5),
        ),
    )


@pytest.mark.parametrize("mode", ["sum", "product"])
@pytest.mark.parametrize("fp32", [True, False])
def test_full_spectral_phase_and_factorization_are_preserved(mode: str, fp32: bool) -> None:
    task = priors.generate_task(_recipe(mode, 0.71, fp32), seed=173, task_id=0)
    card = json.loads(task.mechanism_json)
    knots = np.asarray(card["support"], dtype=np.float32 if fp32 else np.float64)[:, 0]
    assert len(knots) > 256
    assert len(knots) % 32
    delta = knots[:, None] - knots[None, :]
    amplitude = np.exp(-0.5 * (delta / 0.5) ** 2)
    spectral = amplitude * np.cos(2 * math.pi * np.remainder(delta * 0.71, 1))
    # Floating-point reduction of a negative phase can round differently.
    assert not np.array_equal(spectral, spectral.T)
    stationary = np.exp(-0.5 * (delta / 0.125) ** 2)
    covariance = 0.5 * stationary + 0.5 * spectral if mode == "sum" else stationary * spectral
    eigenvalues, vectors = np.linalg.eigh(covariance)
    factor = (vectors * np.sqrt(np.maximum(eigenvalues, 0))) @ vectors.T
    assert float(eigenvalues[0]) == card["minimum_eigenvalue"]
    assert (
        float(np.max(np.abs(factor @ factor.T - covariance))) == card["factor_covariance_max_error"]
    )
    cal = card["calibration_support_indices"]
    expected = float(np.diag(covariance)[cal].mean() - covariance[np.ix_(cal, cal)].mean())
    assert expected == card["expected_calibration_variance"]
    raw = torch.tensor(factor[card["task_support_indices"]]) @ torch.tensor(
        card["standard_normal"], dtype=torch.float32 if fp32 else torch.float64
    )
    scores = (raw - torch.tensor(card["center"])) / torch.tensor(card["scale"])
    torch.testing.assert_close(task.scores, scores, atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize("fp32", [True, False])
def test_large_spectral_refusal_does_not_skip_the_offending_block(fp32: bool) -> None:
    with pytest.raises(ValueError, match="spectral phase exceeds"):
        priors.generate_task(_recipe("sum", 1e6 if fp32 else 1e15, fp32), seed=173, task_id=0)
