"""Only synthetic fixtures fit a line. Development uses an algebraic residual bound."""

import sys
from importlib import import_module
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest


@pytest.fixture
def analyst(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    root = Path(__file__).parents[2]
    paths = ["docs/verification/issue367/tabicl", "scripts/mixture367", "scripts"]
    monkeypatch.setattr(sys, "path", [*(str(root / p) for p in paths), *sys.path])
    return import_module("loss_bound")


@pytest.mark.parametrize("classes", [0, 2, 4])
def test_unconstrained_bound_matches_least_squares_on_toy_examples(
    analyst: ModuleType, classes: int
) -> None:
    rng = np.random.default_rng(42)
    if classes:
        y = np.eye(classes)[np.arange(16) % classes]
        raw = y + rng.normal(size=y.shape)
        p = np.exp(raw) / np.exp(raw).sum(1, keepdims=True)
    else:
        y = rng.normal(size=(16, 1))
        p = 1.4 * y + rng.normal(size=y.shape)
    # One common multiplier for the whole output and a separate offset per dimension.
    basis = np.tile(np.eye(y.shape[1]), (len(y), 1))
    design = np.column_stack((p.ravel(), basis))
    fitted = design @ np.linalg.lstsq(design, y.ravel(), rcond=None)[0]

    def error(q: np.ndarray) -> float:
        mse = float(np.square(y - q).sum() / len(y))
        return mse if classes else mse**0.5

    constant = error(y.mean(0))
    observed = error(p)
    evidence = analyst.paper_errors.parts(
        [str(i % classes) for i in range(len(y))] if classes else y.ravel().tolist(),
        p.tolist() if classes else p.ravel().tolist(),
        observed,
        [str(i) for i in range(classes)],
    )
    evidence["skill"] = (constant - observed) / (constant + observed)
    result = analyst.decompose(evidence, regression=not classes)
    best = error(fitted.reshape(y.shape))
    assert result["upper_skill"] == pytest.approx((constant - best) / (constant + best))
    assert result["upper_skill"] >= evidence["skill"]
    with pytest.raises(ValueError, match="identity"):
        analyst.decompose(
            dict(evidence, normalized_mse=evidence["normalized_mse"] + 1), regression=False
        )


def test_constant_prediction_cannot_explain_centered_variation(analyst: ModuleType) -> None:
    evidence = analyst.paper_errors.parts([-1, 1], [1, 1], 2**0.5, [])
    evidence["skill"] = (1 - 2**0.5) / (1 + 2**0.5)
    item = analyst.decompose(evidence, regression=True)
    assert item["residual"] == 1
    assert item["mean_error"] == 1
    assert item["upper_skill"] == pytest.approx(0)


def test_perfect_and_reversed_results_have_no_irreducible_linear_error(analyst: ModuleType) -> None:
    for m in (-1, 1):
        loss = abs(1 - m)
        evidence = analyst.paper_errors.parts([-1, 1], [-m, m], loss, [])
        evidence["skill"] = (1 - loss) / (1 + loss)
        bound = analyst.decompose(evidence, regression=True)
        assert bound["upper_skill"] == pytest.approx(1)
        assert bound["spread_error"] == pytest.approx(loss**2)
        assert bound["residual"] == 0
