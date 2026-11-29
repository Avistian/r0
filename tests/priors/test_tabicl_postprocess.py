"""Independent original-row oracles and mutation/resource boundaries."""

import json
from dataclasses import asdict, replace

import numpy as np
import pytest

from r0.modules.priors.lib.causal_limits import CausalLimits
from r0.modules.priors.lib.generator_snapshot import snapshot_generator
from r0.modules.priors.lib.raw_draw_records import RawDrawLimits
from r0.modules.priors.lib.tabicl_postprocess import (
    TabICLPostprocessOptions,
    sample_tabicl_postprocess,
)
from r0.modules.priors.lib.tabicl_postprocess_decoding import tabicl_postprocess_from_dict

ENGINES = ["PCG64", "PCG64DXSM", "Philox", "SFC64", "MT19937"]


def features(rows: int = 8):
    index = np.arange(rows, dtype=np.float64)
    return np.column_stack((np.ones(rows), index, np.zeros(rows), -index, np.full(rows, 42.0)))


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("context", [0, 1, 4, 8, 19])
def test_original_row_repair_independent_oracle(engine: str, context: int):
    x = features()
    y = np.array([0, 0, 0, 0, 7, 7, 7, 7], dtype=np.int64)
    rng = np.random.Generator(getattr(np.random, engine)(12))
    oracle = np.random.Generator(getattr(np.random, engine)(12))
    attempts: list[tuple[int, ...]] = []
    expected = tuple(range(8))
    valid = False
    for _ in range(10):
        permutation = oracle.permutation(8)
        attempts.append(tuple(map(int, permutation)))
        labels = y[permutation]
        left, right = set(labels[:context]), set(labels[context:])
        if len(left) >= 2 and left == right:
            expected, valid = attempts[-1], True
            break
    record = sample_tabicl_postprocess(x, y, TabICLPostprocessOptions(4, context, False), rng=rng)
    assert record.selected_columns == (1, 3)
    assert record.attempted_permutations == tuple(attempts)
    assert record.row_permutation == expected
    assert record.valid is valid
    assert record.reason == ("valid" if valid else "class-split")
    assert record.final == snapshot_generator(oracle) == snapshot_generator(rng)
    assert len(record.raw) == len(attempts)
    for raw, permutation in zip(record.raw, attempts, strict=True):
        assert raw.values == permutation
    actual_x, actual_y = record.apply(x, y)
    oracle_x = np.zeros_like(x)
    oracle_x[:, :2] = x[np.asarray(expected)][:, [1, 3]]
    np.testing.assert_array_equal(actual_x, oracle_x)
    np.testing.assert_array_equal(actual_y, y[np.asarray(expected)])
    assert np.array_equal(x, features())
    payload = json.loads(json.dumps(asdict(record)))
    assert tabicl_postprocess_from_dict(payload, x, y) == record
    payload["active_features"] = 3
    with pytest.raises(ValueError, match="replay"):
        tabicl_postprocess_from_dict(payload, x, y)


@pytest.mark.parametrize("engine", ENGINES)
def test_valid_occupied_sets_and_regression_consume_no_draws(engine: str):
    x = features()
    rng = np.random.Generator(getattr(np.random, engine)(4))
    initial = snapshot_generator(rng)
    for regression, context in [(False, 4), (True, 0), (True, 19)]:
        y = (
            np.arange(8, dtype=np.float64)
            if regression
            else np.array([3, 9, 3, 9, 9, 3, 9, 3], dtype=np.int64)
        )
        record = sample_tabicl_postprocess(
            x, y, TabICLPostprocessOptions(4, context, regression), rng=rng
        )
        assert record.valid
        assert record.raw == record.attempted_permutations == ()
        assert record.initial == record.final == initial == snapshot_generator(rng)
        assert record.row_permutation == tuple(range(8))


@pytest.mark.parametrize("engine", ENGINES)
def test_single_class_still_ten_draws_and_no_features_zero_draws(engine: str):
    rng = np.random.Generator(getattr(np.random, engine)(2))
    x, y = features(), np.ones(8, dtype=np.float64)
    record = sample_tabicl_postprocess(x, y, TabICLPostprocessOptions(4, 4, False), rng=rng)
    assert not record.valid
    assert len(record.raw) == 10
    assert record.row_permutation == tuple(range(8))
    for active in (0, 1):
        initial = snapshot_generator(rng)
        empty = sample_tabicl_postprocess(x, y, TabICLPostprocessOptions(active, 4, False), rng=rng)
        assert empty.reason == "no-features"
        assert not empty.valid
        assert empty.active_features == 0
        assert empty.raw == ()
        assert initial == snapshot_generator(rng)
        output, labels = empty.apply(x, y)
        np.testing.assert_array_equal(output, np.zeros_like(x))
        np.testing.assert_array_equal(labels, y)


def test_rejection_rollback_and_mutation_boundaries():
    x, y = features(), np.ones(8, dtype=np.int64)
    rng = np.random.default_rng(0)
    initial = snapshot_generator(rng)
    options = TabICLPostprocessOptions(4, 4, False)
    for bad in (
        replace(options, raw_limits=RawDrawLimits(draws=2)),
        replace(options, limits=CausalLimits(parameters=1)),
        replace(options, limits=CausalLimits(working_bytes=1)),
    ):
        with pytest.raises(ValueError, match="limit|options"):
            sample_tabicl_postprocess(x, y, bad, rng=rng)
        assert snapshot_generator(rng) == initial
    record = sample_tabicl_postprocess(x, y, options, rng=rng)
    for attribute, value in [
        ("active_features", True),
        ("valid", 0),
        ("row_permutation", tuple(reversed(range(8)))),
    ]:
        mutated = replace(record)
        object.__setattr__(mutated, attribute, value)
        with pytest.raises(ValueError, match="replay"):
            mutated.apply(x, y)
    altered_x = x.copy()
    altered_x[0, 4] += 1
    with pytest.raises(ValueError, match="identity"):
        record.apply(altered_x, y)
    with pytest.raises(ValueError, match="identity"):
        record.apply(x, y.astype(np.float64))
    nested = replace(options)
    object.__setattr__(nested, "regression", 1)
    with pytest.raises(ValueError, match="limit|options"):
        sample_tabicl_postprocess(x, y, nested, rng=rng)
    with pytest.raises(ValueError, match="caller cap"):
        tabicl_postprocess_from_dict(
            json.loads(json.dumps(asdict(record))), x, y, limits=CausalLimits(parameters=1000)
        )


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf")])
def test_finite_input_contract(bad: float):
    x, y = features(), np.ones(8, dtype=np.float64)
    rng = np.random.default_rng(0)
    before = snapshot_generator(rng)
    x[1, 1] = bad
    with pytest.raises(ValueError, match="finite"):
        sample_tabicl_postprocess(x, y, TabICLPostprocessOptions(4, 4, False), rng=rng)
    assert snapshot_generator(rng) == before
    x = features()
    y[0] = bad
    with pytest.raises(ValueError, match="finite"):
        sample_tabicl_postprocess(x, y, TabICLPostprocessOptions(4, 4, True), rng=rng)
    assert snapshot_generator(rng) == before


def test_same_class_count_is_not_same_occupied_set_and_exact_constant_removal():
    x = np.column_stack((np.zeros(6), np.arange(6, dtype=np.float64)))
    x[5, 0] = np.nextafter(0.0, 1.0)
    y = np.array([0, 1, 0, 0, 2, 0], dtype=np.int64)
    record = sample_tabicl_postprocess(
        x, y, TabICLPostprocessOptions(2, 3, False), rng=np.random.default_rng(7)
    )
    assert record.selected_columns == (0, 1)
    assert not record.valid
    assert len(record.attempted_permutations) == 10
    assert record.row_permutation == tuple(range(6))
    actual_x, actual_y = record.apply(x, y)
    np.testing.assert_array_equal(actual_x, x)
    np.testing.assert_array_equal(actual_y, y)
