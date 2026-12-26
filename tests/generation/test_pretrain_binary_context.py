"""An opt-in CPU diagnostic uses no query features, labels or model fitting."""

from importlib import import_module
from typing import Any

import numpy as np
import pytest


@pytest.fixture
def choose(pretrain_scripts: None) -> Any:
    return import_module("pretrain.binary_context").select


def test_hold_out_every_context_row_once_and_refuse_to_remove_a_one_sided_tail(choose: Any):
    labels = np.tile([0, 1], 100)
    seen: list[int] = []

    def probability(train: Any, probe: Any) -> Any:
        assert len(train) == len(probe) == 100
        assert set(train).isdisjoint(probe)
        assert sorted([*train, *probe]) == list(range(200))
        seen.extend(probe.tolist())
        return np.where(probe == 1, 0.01, np.where(probe % 2, 0.95, 0.03))

    kept, reason = choose(labels, probability)
    assert sorted(seen) == list(range(200))
    assert reason == "no_bidirectional_conflict"
    np.testing.assert_array_equal(kept, np.arange(200))


def test_keep_both_classes_and_cap_conflicting_rows_without_changing_given_labels(choose: Any):
    original = np.tile([0, 1], 100)
    labels = original.copy()
    labels[:16] = 1 - labels[:16]

    def probability(_train: Any, probe: Any) -> Any:
        return np.where(probe % 2, 0.99, 0.01)

    kept, reason = choose(labels, probability)
    assert reason == "filtered"
    assert len(kept) == 190
    assert np.all(np.diff(kept) > 0)
    assert set(range(16, 200)) <= set(kept)

    def inverted(train: Any, probe: Any) -> Any:
        return 1 - probability(train, probe)

    swapped, _ = choose(1 - labels, inverted)
    np.testing.assert_array_equal(kept, swapped)
    np.testing.assert_array_equal(labels[:16], 1 - original[:16])


def test_small_and_ambiguous_contexts_are_left_intact(choose: Any):
    labels = np.tile([0, 1], 50)
    assert choose(labels, None)[1] == "limited_support"
    imbalanced = np.r_[np.zeros(190, dtype=int), np.ones(10, dtype=int)]
    assert choose(imbalanced, None)[1] == "limited_support"
    labels = np.tile([0, 1], 80)

    def uniform(_train: Any, probe: Any) -> Any:
        return np.full(len(probe), 0.5)

    assert choose(labels, uniform)[1] == "weak_ranking"
    with pytest.raises(ValueError, match="binary"):
        choose(labels * 2, None)
    with pytest.raises(ValueError, match="binary"):
        choose(labels.reshape(80, 2), None)
    for invalid in [np.nan, 1.01, -1.0]:

        def invalid_probability(_train: Any, probe: Any, value: float = invalid) -> Any:
            return np.full(len(probe), value)

        with pytest.raises(ValueError, match="probability"):
            choose(labels, invalid_probability)


def test_sparse_contradictions_cannot_remove_examples(choose: Any):
    labels = np.tile([0, 1], 100)

    def alternating(_train: Any, probe: Any) -> Any:
        return np.where(probe % 2, 0.99, 0.01)

    for count in (2, 7, 8):
        exposed = labels.copy()
        exposed[:count] = 1 - exposed[:count]
        keep, reason = choose(exposed, alternating)
        if count < 8:
            assert reason == "sparse_conflict"
            np.testing.assert_array_equal(keep, np.arange(200))
        else:
            assert reason == "filtered"
            np.testing.assert_array_equal(keep, np.arange(8, 200))
