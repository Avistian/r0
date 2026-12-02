"""Independent isotropic RBF geometry for standard independent Gaussian inputs."""

import json

import numpy as np

from r0.modules import priors as p
from r0.modules.priors.lib.kernels import kernel_covariance


def expected_cross_row(dimension, length_scale):
    # X-X' ~ N(0, 2I); Gaussian quadratic Laplace transform, no generated labels.
    return (1.0 + 2.0 / length_scale**2) ** (-dimension / 2.0)


def participation(matrix):
    trace = float(np.trace(matrix))
    denominator = float(np.sum(matrix * matrix))
    return trace * trace / denominator if denominator else None


def inspect(task, length_scale):
    recipe = json.loads(task.recipe_json)["recipe"]
    inputs = recipe["inputs"]
    kernels = recipe["kernels"]
    if (
        recipe["version"] != "exact-gp-v1"
        or recipe["combine"] != "sum"
        or inputs["distribution"] != "gaussian"
        or inputs["location"] != 0
        or inputs["scale"] != 1
        or inputs["bound"] is not None
        or len(kernels) != 1
        or kernels[0]["kind"] != "rbf"
        or kernels[0]["length_scale"] != length_scale
        or kernels[0]["weight"] != 1
        or kernels[0]["axes"]
        or kernels[0]["feature_scales"]
        or recipe["task"]["active_features"] != task.inputs.shape[1]
    ):
        raise ValueError(
            "analytic geometry requires the declared isotropic standard-Gaussian profile"
        )
    context = task.context_indices.numpy()
    x = task.inputs[context].numpy()
    squared = np.sum((x[:, None, :] - x[None, :, :]) ** 2, axis=2)
    expected = np.exp(-squared / (2 * length_scale**2))
    actual, _ = kernel_covariance(x, (p.StationaryKernel(length_scale=length_scale),), "sum")
    error = float(np.max(np.abs(actual - expected)))
    if error > 1e-12:
        raise AssertionError(f"native kernel differs from independent formula: {error}")
    off_diagonal = expected[~np.eye(len(x), dtype=bool)]
    centered = expected - expected.mean(axis=0) - expected.mean(axis=1)[:, None] + expected.mean()
    report = {
        "context_rows": context.tolist(),
        "dimension": x.shape[1],
        "length_scale": length_scale,
        "input_law": "independent standard Gaussian, no truncation",
        "kernel": "unit-diagonal exp(-squared_distance/(2*length_scale**2))",
        "meaning": "latent kernel before output calibration and observation noise",
        "expected_independent_cross_row": expected_cross_row(x.shape[1], length_scale),
        "empirical_off_diagonal_mean": float(off_diagonal.mean()),
        "empirical_off_diagonal_quantiles": dict(
            zip(
                ("min", "p10", "median", "p90", "max"),
                np.quantile(off_diagonal, [0, 0.1, 0.5, 0.9, 1]).tolist(),
                strict=True,
            )
        ),
        "participation_ratio": participation(expected),
        "centered_participation_ratio": participation(centered),
        "native_kernel_max_error": error,
    }
    return report, {"context_inputs": x, "expected_kernel": expected, "native_kernel": actual}
