"""Shadow calibration must preserve every hard prediction and binary ranking."""

from importlib import import_module

import numpy as np
import pytest


def test_symmetric_probability_adjustment_preserves_decisions_and_order(pretrain_scripts: None):
    transform = import_module("pretrain.binary_probability").adjust
    p = np.linspace(0, 1, 10001, dtype=np.float64)
    src = np.stack((1 - p, p), axis=1)
    original = src.copy()
    assert np.array_equal(transform(src, conflict=False), original)
    out = transform(src, conflict=True)
    assert np.array_equal(src, original)
    np.testing.assert_array_equal(src.argmax(1), out.argmax(1))
    np.testing.assert_allclose(out.sum(1), 1)
    np.testing.assert_allclose(out, transform(src[:, ::-1], conflict=True)[:, ::-1])
    assert np.all(np.diff(out[:, 1]) > 0)
    assert 0.045 < np.abs(out - src).max() < 0.049
    np.testing.assert_array_equal(out[::5000], src[::5000])


def test_skip_invalid_probabilities_only_by_refusing_them(pretrain_scripts: None):
    transform = import_module("pretrain.binary_probability").adjust
    for v in ([0.7, 0.3], [[-1.0, 2.0]], [[0.9, 0.3]], [[0.0, np.nan]], [[1.0]], [[1, 0]]):
        for trigger in (True, False):
            with pytest.raises(ValueError, match="probability"):
                transform(np.array(v), conflict=trigger)
    with pytest.raises(ValueError, match="flag"):
        transform(np.array([[0.7, 0.3]]), conflict="false")
