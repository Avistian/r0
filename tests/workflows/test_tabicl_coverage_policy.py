"""The extra coverage draw keeps its request when a graph or mask fails."""

import sys
from collections import Counter
from dataclasses import replace
from importlib import import_module
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest


@pytest.fixture
def policy(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    monkeypatch.setattr(sys, "path", [str(Path(__file__).parents[2] / "scripts"), *sys.path])
    return import_module("mixture367.coverage_policy")


def test_every_cell_has_a_fixed_target_and_four_independent_proposals(policy: ModuleType) -> None:
    plans = [policy.request(i, 0) for i in range(96)]
    assert len({p.slot for p in plans}) == 96
    assert min(p.slot for p in plans) > 10799
    assert Counter(p.task for p in plans) == {"binary": 32, "multiclass": 32, "regression": 32}
    assert sorted(Counter((p.task, p.band, bool(p.rate)) for p in plans).values()) == [4] * 24
    assert sum(p.rare for p in plans) == 16
    assert sum(p.hard for p in plans) == 8
    assert sum(p.rare and bool(p.quarters) for p in plans) == 12
    assert sum(p.hard and bool(p.quarters) for p in plans) == 6
    assert sum(bool(p.quarters) for p in plans) == 72
    assert any(all(p.levels) for p in plans)
    assert any(p.width > 128 for p in plans)
    assert all(2 <= p.width <= 256 and p.width == len(p.levels) for p in plans)
    for i, p in enumerate(plans):
        next_plan = policy.request(i, 1)
        assert next_plan == replace(p, seed=p.seed + 1, attempt=1)
    for i, j in [(-1, 0), (0, 256), (True, 0), (0, True)]:
        with pytest.raises(ValueError, match="address"):
            policy.request(i, j)


def test_missingness_depends_only_on_visible_features_and_fixed_context(policy: ModuleType) -> None:
    data = np.random.default_rng(42).standard_normal((4096, 6), dtype=np.float32)
    for kind in ("random", "conditional"):
        observed = policy.mask(data, (0, 0, 0, 0, 3, 7), kind, 0.09, 31415)
        assert np.isfinite(data).all()
        assert np.isnan(observed[:3072, -2:]).any()
        assert np.isnan(observed[:3072, :4]).any()
        assert np.isnan(observed[3072:]).any()
        altered = data.copy()
        altered[3072:] *= -9999
        compare = policy.mask(altered, (0, 0, 0, 0, 3, 7), kind, 0.09, 31415)
        np.testing.assert_equal(observed[:3072], compare[:3072])
        np.testing.assert_equal(observed, policy.mask(data, (0, 0, 0, 0, 3, 7), kind, 0.09, 31415))
    np.testing.assert_equal(data, policy.mask(data, (0,) * 6, "none", 0.0, 3))


def test_hardness_screen_and_recheck_use_different_labeled_examples(policy: ModuleType) -> None:
    a, b = policy.splits(43)
    assert a.shape == b.shape == (1024,)
    assert len(set(a) | set(b)) == 2048
    assert min(a.min(), b.min()) >= 0
    assert max(a.max(), b.max()) < 3072
    assert not policy.hard_enough(0.019999)
    assert policy.hard_enough(0.02)
    assert policy.hard_enough(0.149999)
    assert not policy.hard_enough(0.15)
    assert not policy.hard_enough(float("nan"))


def test_repetition_and_minority_rules_use_the_labeled_windows(policy: ModuleType) -> None:
    y = np.zeros(3072, dtype=np.int64)
    y[:612] = 1
    assert policy.rare_enough(y)
    y[612] = 1
    assert not policy.rare_enough(y)
    x = np.arange(len(y), dtype=np.float32)[:, None]
    x[:8] = np.nan
    assert policy.diverse(x, y, 2)
    assert not policy.diverse(x % 12, y, 2)
    assert not policy.diverse(y[:, None].astype(float), y, 2)
