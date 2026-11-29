"""Hand-calculated conversion oracles; no upstream implementation as oracle."""

from typing import Any, cast

import numpy as np
import pytest

from r0.modules.priors.lib.tabicl_conversion_math import (
    balanced_binary,
    boundary_labels,
    permute_occupied_classes,
    source_outlier_clamp,
    source_standardize,
)


def test_sample_sd_floor_and_singleton():
    # [-2, 0, 2] has sample SD 2. Tiny column's SD is floored, not increased.
    values = np.array([[1.0, -1e-7], [3.0, 0.0], [5.0, 1e-7]])
    np.testing.assert_allclose(source_standardize(values), [[-1, -0.1], [0, 0], [1, 0.1]])
    np.testing.assert_array_equal(source_standardize(np.array([[8.0, -3.0]])), [[0, 0]])
    np.testing.assert_array_equal(source_standardize(np.full((3, 2), 7.0)), np.zeros((3, 2)))


def test_standardization_clip_is_after_scaling():
    np.testing.assert_array_equal(
        source_standardize(np.array([[1.0], [3.0], [5.0]]), clip_value=0.5),
        [[-0.5], [0], [0.5]],
    )


def test_two_pass_outlier_recomputes_sample_statistics():
    # Twenty zeros and 100: first mean=100/21, SD=100/sqrt(21).
    # Only 100 exceeds mean+4SD. Retained zeros have floored SD=1e-6.
    values = np.array([[0.0]] * 20 + [[100.0]])
    expected = np.array([[0.0]] * 20 + [[4e-6]])
    np.testing.assert_array_equal(source_outlier_clamp(values), expected)
    np.testing.assert_array_equal(values[-1], [100])


def test_outlier_recomputed_nonconstant_column():
    # Alternating -1,+1 twenty times: retained mean=0, sample variance=40/39.
    values = np.array([[-1.0], [1.0]] * 20 + [[100.0]])
    expected = values.copy()
    expected[-1, 0] = 4 * np.sqrt(40 / 39)
    np.testing.assert_allclose(source_outlier_clamp(values), expected, rtol=1e-14)


def test_outlier_zero_variance_and_mask_fallbacks():
    np.testing.assert_array_equal(source_outlier_clamp(np.array([[9.0]])), [[9]])
    np.testing.assert_array_equal(source_outlier_clamp(np.full((4, 2), 3.0)), np.full((4, 2), 3))
    # Zero threshold retains nothing for [0,2], so original mean is fallback.
    np.testing.assert_array_equal(
        source_outlier_clamp(np.array([[0.0], [2.0]]), threshold=0), [[1], [1]]
    )
    # With three rows, only 1 remains; corrected SD is undefined -> zero.
    np.testing.assert_array_equal(
        source_outlier_clamp(np.array([[0.0], [1.0], [2.0]]), threshold=0.1), [[1], [1], [1]]
    )


def test_boundaries_preserve_duplicates_unsorted_order_and_strict_ties():
    values = np.array([-2.0, 0.0, 1.0, 2.0, 3.0])
    np.testing.assert_array_equal(
        boundary_labels(values, np.array([2.0, 0.0, 0.0])), [0, 0, 2, 2, 3]
    )
    # Explicit rank draws with replacement: rows [1,1,3] select [0,0,2].
    np.testing.assert_array_equal(boundary_labels(values, values[[1, 1, 3]]), [0, 0, 2, 2, 3])


def test_occupied_permutation_and_singleton_are_not_declared_class_count():
    labels = np.array([8, 2, 8, 5], dtype=np.int64)
    np.testing.assert_array_equal(
        permute_occupied_classes(labels, np.array([2, 0, 1])), [1, 2, 1, 0]
    )
    np.testing.assert_array_equal(permute_occupied_classes(np.array([7, 7]), np.array([0])), [7, 7])
    for bad in (np.array([0, 0, 1]), np.array([0, 1]), np.array([0, 1, 3])):
        with pytest.raises(ValueError, match="permutation"):
            permute_occupied_classes(labels, bad)


def test_balanced_uses_lower_median_and_strict_ties():
    np.testing.assert_array_equal(balanced_binary(np.array([0.0, 1.0, 1.0, 2.0])), [0, 0, 0, 1])
    np.testing.assert_array_equal(balanced_binary(np.array([5.0, 5.0, 5.0])), [0, 0, 0])
    np.testing.assert_array_equal(balanced_binary(np.array([4.0])), [0])
    np.testing.assert_array_equal(balanced_binary(np.array([4.0, 0.0, 2.0, 1.0])), [1, 0, 1, 0])


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_nonfinite_rejected(bad: float):
    values = np.array([0.0, bad])
    for operation in (source_outlier_clamp, source_standardize):
        with pytest.raises(ValueError, match="finite"):
            operation(values[:, None])
    with pytest.raises(ValueError, match="finite"):
        balanced_binary(values)
    with pytest.raises(ValueError, match="finite"):
        boundary_labels(values, np.array([0.0]))
    with pytest.raises(ValueError, match="finite"):
        boundary_labels(np.array([0.0]), values)


def test_shapes_dtypes_and_numeric_overflow_reject():
    for values in (np.array([1.0]), np.empty((0, 2)), np.ones((2, 1), dtype=np.float32)):
        with pytest.raises(ValueError, match="float64"):
            source_standardize(cast(Any, values))
    for operation in (source_outlier_clamp, source_standardize):
        with pytest.raises(ValueError, match="arithmetic"):
            operation(np.array([[-1e308], [1e308]]))
