"""Scalar RBF/Cholesky and frozen target equations independent of r0 evaluators."""

import math
from typing import Any

import numpy as np

from r0.modules import priors as p


def values(target: p.GPColumnTarget, rows: Any) -> np.ndarray[Any, Any]:
    result = []
    for row in rows:
        x = [float(v) for v in row]
        if target.family == "neural":
            x = [
                math.tanh(math.fsum(v * target.hidden[i][j] for i, v in enumerate(x)) + bias)
                for j, bias in enumerate(target.hidden_bias)
            ]
        y = [
            math.fsum(v * target.weights[i][j] for i, v in enumerate(x)) + bias
            for j, bias in enumerate(target.bias)
        ]
        if target.family == "quadratic":
            y = [
                v + math.fsum(x[i] * q[i][j] * x[j] for i in range(len(x)) for j in range(len(x)))
                for v, q in zip(y, target.quadratic, strict=True)
            ]
        result.append(y)
    return np.asarray(result)


def normalized(target: p.GPColumnTarget, rows: Any, calibration: Any) -> np.ndarray[Any, Any]:
    fit = values(target, calibration)
    return (values(target, rows) - fit.mean(axis=0)) / np.maximum(fit.std(axis=0), 1e-8)


def gp_draw(draw: p.GPColumnDraw) -> dict[str, Any]:
    n, columns = len(draw.locations), len(draw.innovations[0])
    expected = np.zeros((n, columns))
    covariance_error = factor_error = 0.0
    for column in range(columns):
        index = 0 if len(draw.kernels) == 1 else column
        kernel = draw.kernels[index]
        covariance = [
            [
                kernel.amplitude**2
                * math.exp(
                    -0.5
                    * math.fsum(
                        ((a - b) / kernel.length_scale) ** 2 for a, b in zip(x, y, strict=True)
                    )
                )
                for y in draw.locations
            ]
            for x in draw.locations
        ]
        factor = [[0.0] * n for _ in range(n)]
        for i in range(n):
            for j in range(i + 1):
                residual = covariance[i][j] - math.fsum(
                    factor[i][k] * factor[j][k] for k in range(j)
                )
                factor[i][j] = math.sqrt(residual) if i == j else residual / factor[j][j]
        for i in range(n):
            expected[i, column] = math.fsum(
                factor[i][j] * draw.innovations[j][column] for j in range(i + 1)
            )
        covariance_error = max(
            covariance_error, float(np.max(np.abs(np.asarray(covariance) - draw.covariance[index])))
        )
        factor_error = max(
            factor_error, float(np.max(np.abs(np.asarray(factor) - draw.factors[index])))
        )
    error = float(np.max(np.abs(expected - draw.values)))
    return {
        "passed": error < 1e-10 and covariance_error < 1e-10 and factor_error < 1e-10,
        "covariance_max_error": covariance_error,
        "factor_max_error": factor_error,
        "values_max_error": error,
        "scope": "RBF covariance and conditional linear algebra; not RNG distribution",
    }
