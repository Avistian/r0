"""Independent NumPy draw-order and arithmetic checks for retained conversion."""

import json
from dataclasses import asdict, replace

import numpy as np
import pytest
from numpy.typing import NDArray

from r0.modules.priors.lib.generator_snapshot import snapshot_generator
from r0.modules.priors.lib.raw_draw_capture import RawDrawLedger
from r0.modules.priors.lib.raw_draw_records import RawDrawLimits
from r0.modules.priors.lib.tabicl_conversion_decoding import tabicl_conversion_from_dict
from r0.modules.priors.lib.tabicl_conversion_options import TabICLConversionOptions
from r0.modules.priors.lib.tabicl_conversion_record import sample_tabicl_conversion
from r0.modules.priors.lib.tabicl_conversion_sampling import sample_tabicl_class_count


def table():
    x = np.column_stack((np.arange(6.0), np.arange(6.0)[::-1]))
    return x, np.arange(6.0)[:, None]


def generator(engine: str, seed: int) -> np.random.Generator:
    return np.random.Generator(getattr(np.random, engine)(seed))


@pytest.mark.parametrize("engine", ["PCG64", "PCG64DXSM", "Philox", "SFC64", "MT19937"])
@pytest.mark.parametrize("mode", ["rank", "value"])
@pytest.mark.parametrize("seed", [0, 3, 17])
def test_no_category_conversion_direct_numpy_oracle(mode: str, seed: int, engine: str):
    x, y = table()
    options = TabICLConversionOptions(3, 4, mode, cat_prob=0, scale_by_max_features=True)
    actual_rng = generator(engine, seed)
    result = sample_tabicl_conversion(x, y, options, rng=actual_rng)
    oracle = generator(engine, seed)
    oracle.random()  # Even cat_prob=0 consumes the table gate.
    order = oracle.permutation(2)
    # Six consecutive integers have mean 2.5 and sample variance 3.5.
    expected_x = np.pad(((x - 2.5) / np.sqrt(3.5))[:, order] * 1.5, ((0, 0), (0, 1)))
    z = (y[:, 0] - 2.5) / np.sqrt(3.5)
    boundaries = z[oracle.integers(6, size=3)] if mode == "rank" else oracle.normal(size=3)
    labels = np.array([sum(value > boundary for boundary in boundaries) for value in z])

    def permute(values: NDArray[np.int64]):
        occupied = sorted(set(values.tolist()))
        if len(occupied) <= 1:
            return values
        permutation = oracle.permutation(len(occupied))
        return np.array([permutation[occupied.index(value)] for value in values])

    if oracle.random() > 0:
        labels = permute(labels)
    if oracle.random() > 0.5:
        labels = 3 - labels
    labels = permute(labels)
    np.testing.assert_allclose(result.features, expected_x, rtol=1e-14, atol=0)
    np.testing.assert_array_equal(result.targets, labels)
    assert result.final == snapshot_generator(oracle) == snapshot_generator(actual_rng)
    result.validate_replay(x, y)
    np.testing.assert_array_equal(x[:, 0], np.arange(6.0))


def test_categorical_features_direct_draw_order_oracle():
    x, y = table()
    options = TabICLConversionOptions(2, 0, "rank", cat_prob=1, max_categories=7)
    result = sample_tabicl_conversion(x, y, options, rng=np.random.default_rng(0))
    oracle = np.random.default_rng(0)
    assert oracle.random() < 1
    probability = oracle.random()
    transformed = x.copy()
    selected: list[int] = []
    for column in range(2):
        if oracle.random() >= probability:
            continue
        selected.append(column)
        count = min(max(round(10 * oracle.gamma(1)), 2), 7)
        boundaries = transformed[oracle.integers(6, size=count - 1), column]
        labels = np.array(
            [sum(value > boundary for boundary in boundaries) for value in transformed[:, column]]
        )
        if oracle.random() > 0.3:
            occupied = sorted(set(labels.tolist()))
            if len(occupied) > 1:
                order = oracle.permutation(len(occupied))
                labels = np.array([order[occupied.index(value)] for value in labels])
        if oracle.random() > 0.5:
            labels = count - 1 - labels
        transformed[:, column] = labels
    assert selected  # Seed zero actually traverses the categorical branch.
    # Six finite rows cannot exceed the first-pass four sample-SD bounds.
    expected = (transformed - transformed.mean(axis=0)) / np.maximum(
        transformed.std(axis=0, ddof=1), 1e-6
    )
    expected = np.clip(expected, -100, 100)[:, oracle.permutation(2)]
    np.testing.assert_allclose(result.features, expected, rtol=1e-14, atol=0)
    np.testing.assert_allclose(result.targets, (y[:, 0] - 2.5) / np.sqrt(3.5))
    assert result.final == snapshot_generator(oracle)
    for column in selected:
        assert f"feature-{column}-category-count" in [r.role for r in result.raw]


def test_regression_skips_all_target_draws():
    x, y = table()
    rng = np.random.default_rng(8)
    result = sample_tabicl_conversion(
        x, y, TabICLConversionOptions(2, 0, "rank", cat_prob=0), rng=rng
    )
    oracle = np.random.default_rng(8)
    oracle.random()
    oracle.permutation(2)
    assert result.final == snapshot_generator(oracle)
    assert [record.role for record in result.raw] == ["categorical-table", "feature-permutation"]
    np.testing.assert_allclose(result.targets, (np.arange(6.0) - 2.5) / np.sqrt(3.5))


@pytest.mark.parametrize("seed", [0, 1, 2, 3, 4])
def test_single_occupied_class_skips_permutations_but_keeps_gates(seed: int):
    x, _ = table()
    y = np.full((6, 1), 7.0)
    result = sample_tabicl_conversion(
        x,
        y,
        TabICLConversionOptions(2, 3, "rank", cat_prob=0, permute_features=False),
        rng=np.random.default_rng(seed),
    )
    oracle = np.random.default_rng(seed)
    oracle.random()
    oracle.integers(6, size=2)
    oracle.random()
    reversed_labels = oracle.random() > 0.5
    np.testing.assert_array_equal(result.targets, [2 if reversed_labels else 0] * 6)
    assert [record.role for record in result.raw] == [
        "categorical-table",
        "target-boundary-rows",
        "target-unordered",
        "target-reverse",
    ]
    assert result.final == snapshot_generator(oracle)


def test_balanced_binary_bypasses_boundaries_and_assigner_gates():
    x, y = table()
    result = sample_tabicl_conversion(
        x,
        y,
        TabICLConversionOptions(2, 2, "value", balanced=True, cat_prob=0, permute_features=False),
        rng=np.random.default_rng(19),
    )
    oracle = np.random.default_rng(19)
    oracle.random()
    permutation = oracle.permutation(2)
    np.testing.assert_array_equal(result.targets, permutation[[0, 0, 0, 1, 1, 1]])
    assert [r.role for r in result.raw] == ["categorical-table", "target-final-permutation"]
    assert result.final == snapshot_generator(oracle)


@pytest.mark.parametrize("seed", list(range(8)))
def test_class_count_source_gate_and_inclusive_uniform(seed: int):
    oracle = np.random.default_rng(seed)
    uniform = oracle.random() > 0.5
    expected = 2 + int(oracle.integers(6)) if uniform else 2
    rng = np.random.default_rng(seed)
    capture = RawDrawLedger()
    with capture.transaction(rng) as (active, ledger):
        actual = sample_tabicl_class_count(7, active, ledger)
    assert actual == expected
    assert snapshot_generator(rng) == snapshot_generator(oracle)
    assert len(capture.freeze()) == (2 if uniform else 1)


@pytest.mark.parametrize("failure", ["raw", "category"])
def test_failed_sampling_rolls_back_complete_caller_rng(failure: str):
    x, y = table()
    options = TabICLConversionOptions(2, 4, "rank", cat_prob=0)
    options = (
        replace(options, raw_limits=RawDrawLimits(draws=1))
        if failure == "raw"
        else replace(options, category_limit=2)
    )
    rng = np.random.default_rng(32)
    before = snapshot_generator(rng)
    with pytest.raises(ValueError, match="limit|budget"):
        sample_tabicl_conversion(x, y, options, rng=rng)
    assert snapshot_generator(rng) == before


def test_mutations_and_changed_inputs_fail_replay():
    x, y = table()
    result = sample_tabicl_conversion(
        x, y, TabICLConversionOptions(2, 3, "value", cat_prob=0), rng=np.random.default_rng(7)
    )
    altered_features = ((result.features[0][0] + 1, *result.features[0][1:]), *result.features[1:])
    for changed in (
        replace(result, targets=(99, *result.targets[1:])),
        replace(result, features=altered_features),
        replace(result, raw=()),
        replace(result, final=snapshot_generator(np.random.default_rng(99))),
    ):
        with pytest.raises(ValueError, match="replay"):
            changed.validate_replay(x, y)
    with pytest.raises(ValueError, match="identity"):
        result.validate_replay(x + 1, y)
    document = json.loads(json.dumps(asdict(result)))
    assert tabicl_conversion_from_dict(document, x, y) == result
    document["targets"][0] = 99
    with pytest.raises(ValueError, match="replay"):
        tabicl_conversion_from_dict(document, x, y)
