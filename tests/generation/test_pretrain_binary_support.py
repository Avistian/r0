"""Label stress must preserve the original episode and both supported classes."""

from importlib import import_module

import numpy as np
import pytest


def test_noise_mask_is_seeded_symmetric_and_preserves_input(pretrain_scripts: None):
    flip = import_module("pretrain.binary_support").flip
    y = np.array([0] * 96 + [1] * 4, dtype=np.int64)
    saved = y.copy()
    changed = flip(y, seed=3, fraction=0.05)
    assert changed.dtype == y.dtype
    assert np.array_equal(saved, y)
    assert not np.shares_memory(changed, y)
    assert np.count_nonzero(changed != y) == 5
    np.testing.assert_array_equal(changed, flip(y, seed=3, fraction=0.05))
    np.testing.assert_array_equal(1 - changed, flip(1 - y, seed=3, fraction=0.05))
    assert not np.array_equal(changed, flip(y, seed=40, fraction=0.05))


def test_keep_a_witness_for_even_one_minority_example(pretrain_scripts: None):
    flip = import_module("pretrain.binary_support").flip
    for minority in (0, 7, 22):
        y = np.zeros(23, dtype=np.int64)
        y[minority] = 1
        for seed in range(50):
            z = flip(y, seed=seed, fraction=0.10)
            assert z[minority] == 1
            assert np.count_nonzero(z != y) == 2
            assert np.array_equal(np.unique(z), [0, 1])
    small = np.array([0, 1])
    assert np.array_equal(flip(small, seed=1, fraction=0.0), small)
    with pytest.raises(ValueError, match="witness"):
        flip(small, seed=1, fraction=0.05)


def test_refuse_wrong_label_type_rate_and_seed(pretrain_scripts: None):
    flip = import_module("pretrain.binary_support").flip
    for y in ([], [0, 1, 2], [1, 1], [[0, 1]], [1.0, 0.0], [1, -1, 0]):
        with pytest.raises(ValueError, match="binary"):
            flip(np.array(y), seed=1, fraction=0.05)
    for fraction in (True, -0.02, 0.101, float("nan"), "0.05"):
        with pytest.raises(ValueError, match="fraction"):
            flip(np.arange(20) % 2, seed=1, fraction=fraction)
    for seed in (False, -1, 3.6):
        with pytest.raises(ValueError, match="seed"):
            flip(np.arange(20) % 2, seed=seed, fraction=0.05)
