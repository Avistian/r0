"""Prediction oracle for CPU-only, bounded ExtraTrees fits."""

import sys
from importlib import import_module
from typing import Any

import numpy as np
import pytest


@pytest.fixture
def forest(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setattr(sys, "path", ["scripts", *sys.path])
    return import_module("graph_supply.forest")


@pytest.mark.parametrize("classes", [0, 2, 7])
def test_oob_predictions_match_pinned_sklearn(forest: Any, classes: int) -> None:
    from sklearn.ensemble import ExtraTreesRegressor  # pyright: ignore[reportMissingTypeStubs]

    forest.install()
    rng = np.random.default_rng(59)
    for n, f in ((65, 5), (301, 13), (521, 128)):
        x = rng.standard_normal((n, f), dtype=np.float32)
        x[:, 0] = 0
        x[:, 2] = np.round(x[:, 2])
        x[:, 3] = x[:, 1]
        y = rng.integers(classes, size=n) if classes else rng.standard_normal(n, dtype=np.float32)
        labels = forest.labels(y, bool(classes))
        ref: Any = ExtraTreesRegressor(
            n_estimators=25, max_depth=6, bootstrap=True, oob_score=True, random_state=1, n_jobs=1
        )
        ref.fit(x, labels if labels.shape[1] > 1 else labels[:, 0])
        predicted = forest.oob(x, labels)
        np.testing.assert_array_equal(
            predicted, ref.oob_prediction_.astype(np.float32).reshape(labels.shape)
        )


def test_filter_blocks_overlarge_and_nonfinite_data(forest: Any) -> None:
    forest.install()
    for n, f in ((4097, 5), (43, 513), (0, 3), (200, 2)):
        x = np.ones((n, f), dtype=np.float32)
        if n == 200:
            x[12, 1] = np.inf
        with pytest.raises(ValueError, match="invalid"):
            forest.oob(x, np.zeros((n, 1), np.float32))


def test_regression_routing_and_tied_responses_use_recorded_engines(forest: Any) -> None:
    forest.install()
    from r0.modules import generation as ref

    rng = np.random.default_rng(791)
    x = rng.standard_normal((2048, 24), dtype=np.float32)
    y = x[:, 0] - x[:, 3] ** 2
    single_pair = y.copy()
    single_pair[0] = single_pair[2]
    triple = single_pair.copy()
    triple[1] = single_pair[2]
    for target, backend in [
        (y, "dense"),
        (single_pair, "dense"),
        (triple, "sklearn-tied"),
        (np.round(y), "sklearn-tied"),
    ]:
        assert forest.backend(target, False) == backend
        args = (0, (x, target))
        assert forest.signal(args, train=1200, context=2048, fp32=True) == ref.routing_signal(
            args, train=1200, context=2048, fp32=True
        )
        assert forest.gate(x, target, False, fp32=True) == ref.mixture_gate(
            x, target, False, fp32=True
        )


def test_outlier_that_only_overflows_the_bootstrap_is_refused(
    forest: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Each mean error is finite. Resampling the outlier multiple times
    # overflows 62 of 200 draws, which used to look like a perfect pass.
    x = np.arange(64, dtype=np.float32).reshape(32, 2)
    y = x[:, 0].copy()
    y[0] = 1.66e19
    predictions = y[:, None] * np.float32(0.9)
    base = (y - y.mean()) ** 2
    model = (y - predictions[:, 0]) ** 2
    assert np.isfinite([base.mean(), model.mean()]).all()
    draws = np.random.default_rng(0).integers(0, len(y), size=(200, len(y)))
    with np.errstate(over="ignore"):
        assert int(np.isinf((base - model)[draws].mean(axis=1)).sum()) == 62

    def predicted(values: Any, target: Any) -> Any:
        return predictions

    monkeypatch.setattr(forest, "oob", predicted)
    with (
        np.errstate(over="ignore"),
        pytest.raises(ValueError, match="filter error arithmetic overflow"),
    ):
        forest.gate(x, y, False, fp32=True)


@pytest.mark.parametrize("dense", [True, False])
def test_overflowed_routing_baseline_cannot_earn_perfect_signal(forest: Any, dense: bool) -> None:
    forest.install()
    source = import_module("graph_supply.source")
    control = import_module("graph_supply.scheduled")
    graph = import_module("graph_supply.graph")
    signs = np.tile(np.array([1.0, -1.0], np.float32), 48)
    x = signs[:, None]
    y = signs * np.float32(4e18)
    y[64:] *= np.float32(0.9)
    if dense:
        y += np.arange(len(y), dtype=np.float32) * np.float32(1e14)
    assert forest.backend(y, False) == ("dense" if dense else "sklearn-tied")
    # All labels and individual squared errors are representable. Only
    # their sum overflows. Finite loss divided by infinity used to score 1.
    err = (y[64:] - y[:64].mean()) ** 2
    assert np.isfinite(err).all()
    assert err.sum(dtype=np.float64) > np.finfo(np.float32).max
    for evaluate in (source.routing_score, control._reference_score):
        stats: dict[str, Any] = {}
        with (
            np.errstate(all="ignore"),
            pytest.raises(graph.Refused, match="routing error arithmetic overflow"),
        ):
            evaluate(x, y, 0, len(y), stats)
        assert "signal" not in stats
    with pytest.raises(graph.Refused, match="routing error arithmetic overflow"):
        forest.signal((0, (x, y)), train=64, context=96, fp32=True)
