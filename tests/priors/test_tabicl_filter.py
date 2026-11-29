"""Independent source-math oracle, native backend and no-refit custody checks."""

import builtins
import json
from dataclasses import asdict, replace
from typing import Any

import numpy as np
import pytest

from r0.modules.priors.lib.causal_limits import CausalLimits
from r0.modules.priors.lib.tabicl_filter import (
    TabICLFilterOptions,
    filter_statistics,
    filter_targets,
    sample_tabicl_filter,
)
from r0.modules.priors.lib.tabicl_filter_decoding import tabicl_filter_from_dict


def fixture_arrays():
    x = np.column_stack((np.linspace(-2, 2, 48), np.arange(48) % 5)).astype(np.float64)
    y = (x[:, 0] ** 2 + x[:, 1] / 3).astype(np.float64)
    return x, y


@pytest.mark.parametrize("classification", [False, True])
def test_disabled_import_and_rng_free(classification: bool, monkeypatch: pytest.MonkeyPatch):
    x, y = fixture_arrays()
    original = builtins.__import__

    def guarded(name: str, *args: Any, **kwargs: Any):
        if name.startswith("sklearn"):
            raise AssertionError("disabled backend import")
        return original(name, *args, **kwargs)

    def forbidden(*args: Any, **kwargs: Any):
        raise AssertionError("disabled RNG use")

    monkeypatch.setattr(builtins, "__import__", guarded)
    monkeypatch.setattr(np.random, "default_rng", forbidden)
    monkeypatch.setattr(np.random, "RandomState", forbidden)
    record = sample_tabicl_filter(x, y, TabICLFilterOptions(), is_classif=classification)
    assert record.reason == "disabled"
    assert not record.filtered
    assert record.forest is record.statistics is None
    record.validate_replay(x, y)
    assert tabicl_filter_from_dict(json.loads(json.dumps(asdict(record))), x, y) == record


@pytest.mark.parametrize(("trivial", "unpredictable"), [(True, False), (False, True), (True, True)])
def test_independent_float32_baseline_nan_mask_and_bootstrap(trivial: bool, unpredictable: bool):
    y = np.array([[0, 1], [1, 0], [1, 0], [0, 1]], dtype=np.float32)
    oob = np.array([[0.2, 0.8], [0.3, 0.7], [np.nan, 0], [0.6, 0.4]], dtype=np.float64)
    options = TabICLFilterOptions(trivial, unpredictable, 0.5)
    result = filter_statistics(y, oob, options)
    # Baseline includes the omitted third row; arithmetic remains float32 here.
    baseline = np.array([0.5, 0.5], dtype=np.float32)
    selected = [0, 1, 3]
    b = np.array([np.sum((y[i] - baseline) ** 2) for i in selected], dtype=np.float32)
    m = np.array([sum((float(y[i, j]) - oob[i, j]) ** 2 for j in range(2)) for i in selected])
    improvement = b - m
    indices = np.random.default_rng(0).integers(0, 3, size=(200, 3))
    pvalue = sum(sum(improvement[int(i)] for i in sample) / 3 <= 0 for sample in indices) / 200
    assert result.baseline_mse == float(b.mean())
    assert result.forest_mse == float(m.mean())
    assert result.pvalue == pvalue
    assert result.valid_rows == (0, 1, 3)
    expected = (
        "trivial"
        if trivial and np.sqrt(m.mean()) <= 0.5 * np.sqrt(b.mean())
        else "unpredictable"
        if unpredictable and pvalue >= 0.05
        else "keep"
    )
    assert result.reason == expected


def test_threshold_equalities_and_precedence():
    y = np.array([[0], [1]], dtype=np.float32)
    oob = np.array([[0.5], [0.5]], dtype=np.float64)
    record = filter_statistics(y, oob, TabICLFilterOptions(True, True, 1.0))
    assert record.pvalue == 1
    assert record.reason == "trivial"
    assert filter_statistics(y, oob, TabICLFilterOptions(False, True)).reason == "unpredictable"
    with pytest.raises(ValueError, match="no valid"):
        filter_statistics(y, np.full((2, 1), np.nan), TabICLFilterOptions(True))


def test_target_encoding_uses_max_label_and_binary_first_column():
    cap = CausalLimits()
    np.testing.assert_array_equal(
        filter_targets(np.array([0, 1, 0]), True, cap), np.array([[1], [0], [1]], dtype=np.float32)
    )
    actual = filter_targets(np.array([0, 3, 0]), True, cap)
    assert actual.shape == (3, 4)
    np.testing.assert_array_equal(actual[:, 1:3], np.zeros((3, 2)))
    np.testing.assert_array_equal(actual[:, 3], [0, 1, 0])
    values = np.array([1 + 2**-25, 3.25], dtype=np.float64)
    np.testing.assert_array_equal(
        filter_targets(values, False, cap), values.astype(np.float32)[:, None]
    )


@pytest.mark.parametrize("kind", ["regression", "binary", "multiclass"])
def test_actual_shared_forest_native_oob_and_no_refit(kind: str, monkeypatch: pytest.MonkeyPatch):
    import sklearn  # pyright: ignore[reportMissingTypeStubs]
    from sklearn.ensemble import ExtraTreesRegressor  # pyright: ignore[reportMissingTypeStubs]

    x, y = fixture_arrays()
    if kind == "binary":
        y = (np.arange(48) % 2).astype(np.int64)
    if kind == "multiclass":
        y = (np.arange(48) % 3).astype(np.int64)
    options = TabICLFilterOptions(True, True)
    record = sample_tabicl_filter(x, y, options, is_classif=kind != "regression")
    assert record.forest is not None
    assert record.forest.backend_version == sklearn.__version__ == "1.9.1"
    assert len(record.forest.trees) == 25
    outputs = filter_targets(y, kind != "regression", options.limits)
    native: Any = ExtraTreesRegressor(
        n_estimators=25, max_depth=6, random_state=1, n_jobs=1, bootstrap=True, oob_score=True
    )
    native.fit(x, outputs[:, 0] if outputs.shape[1] == 1 else outputs)
    np.testing.assert_array_equal(
        np.asarray(record.forest.oob), np.asarray(native.oob_prediction_).reshape(48, -1)
    )
    assert len(record.forest.trees[0].values[0]) == outputs.shape[1]
    payload = json.loads(json.dumps(asdict(record)))
    original = builtins.__import__

    def guarded(name: str, *args: Any, **kwargs: Any):
        if name.startswith("sklearn"):
            raise AssertionError("backend import during replay")
        return original(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded)
    assert tabicl_filter_from_dict(payload, x, y) == record
    record.validate_replay(x, y)
    changed = json.loads(json.dumps(payload))
    changed["forest"]["oob"][0][0] += 0.5
    with pytest.raises(ValueError, match="OOB"):
        tabicl_filter_from_dict(changed, x, y)
    changed = json.loads(json.dumps(payload))
    changed["statistics"]["pvalue"] += 0.125
    with pytest.raises(ValueError, match="statistics"):
        tabicl_filter_from_dict(changed, x, y)
    changed_x = x.copy()
    changed_x[0, 0] += 0.25
    with pytest.raises(ValueError, match="identity"):
        record.validate_replay(changed_x, y)


def test_pre_fit_resource_rejection_and_nested_mutation(monkeypatch: pytest.MonkeyPatch):
    import r0.modules.priors.lib.tabicl_filter_backend as backend

    def forbidden(*args: Any, **kwargs: Any):
        raise AssertionError("backend called before budget admission")

    monkeypatch.setattr(backend, "fit_filter_forest", forbidden)
    x, y = fixture_arrays()
    with pytest.raises(ValueError, match="pre-fit"):
        sample_tabicl_filter(
            x, y, TabICLFilterOptions(True, limits=CausalLimits(parameters=2)), is_classif=False
        )
    options = TabICLFilterOptions()
    object.__setattr__(options, "remove_trivial_datasets", 1)
    with pytest.raises(ValueError, match="options"):
        sample_tabicl_filter(x, y, options, is_classif=False)
    record = sample_tabicl_filter(x, y, TabICLFilterOptions(), is_classif=False)
    changed = replace(record, is_classif=1)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="requires"):
        changed.validate_replay(x, y)


def test_unpredictable_exact_point_zero_five_gate(monkeypatch: pytest.MonkeyPatch):
    class BootstrapFixture:
        def integers(self, low: int, high: int, size: tuple[int, int]):
            assert (low, high, size) == (0, 2, (200, 2))
            indices = np.ones(size, dtype=np.int64)
            indices[:10] = 0
            return indices

    def fixture_rng(seed: int):
        assert seed == 0
        return BootstrapFixture()

    monkeypatch.setattr(np.random, "default_rng", fixture_rng)
    y = np.array([[0], [1]], dtype=np.float32)
    prediction = np.array([[1], [1]], dtype=np.float64)
    result = filter_statistics(y, prediction, TabICLFilterOptions(False, True))
    assert result.pvalue == 0.05
    assert result.reason == "unpredictable"


def test_regression_baseline_keeps_float32_reduction_order():
    y = np.array([[1e8], [1], [-1e8], [3]], dtype=np.float32)
    prediction = np.array([[np.nan], [0], [np.nan], [0]], dtype=np.float64)
    result = filter_statistics(y, prediction, TabICLFilterOptions(False, True))
    # Full-array float32 mean is .75; float64 would incorrectly produce 1.
    assert result.baseline_mse == 2.5625
    assert result.forest_mse == 5.0
    assert result.valid_rows == (1, 3)
