"""The observation rule is decided using labeled rows and never a query label."""

import sys
from importlib import import_module
from typing import Any

import numpy as np
import pytest


@pytest.fixture
def obs(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setattr(sys, "path", ["scripts", "scripts/mixture366", *sys.path])
    return import_module("graph_supply.observation")


@pytest.mark.parametrize("kind", ["random", "conditional"])
@pytest.mark.parametrize("rate", [0.004, 0.025, 0.10, 0.26])
@pytest.mark.parametrize("categorical", [True, False])
def test_full_size_replays_the_archived_mask(
    obs: Any, kind: str, rate: float, categorical: bool
) -> None:
    original = import_module("mixture367.coverage_policy")
    rng = np.random.default_rng(99821)
    values = rng.integers(0, 7, (4096, 9)).astype(np.float32)
    schema = (7,) * 9 if categorical else (0, 0, 0, 0, 7, 7, 7, 7, 7)
    seed = 2**56 + 217
    reference = original.mask(values, schema, kind, rate, seed)
    actual = obs.apply(values, schema, 3072, obs.Policy(kind, rate, seed))
    assert np.array_equal(reference, actual, equal_nan=True)
    assert np.isfinite(values).all()
    assert actual.dtype == np.float32


def test_context_decision_is_independent_of_missing_or_changed_queries(obs: Any) -> None:
    rng = np.random.default_rng(981)
    x = rng.normal(size=(129, 5)).astype(np.float32)
    x[:8, 0] = 0
    y = rng.integers(0, 2, 96, dtype=np.int64)
    first = obs.context_key(x[:96], y, 0, 2)
    x[0, 0] = -0.0
    x[96:] = 1.0e3
    assert first == obs.context_key(x[:96], y, 0, 2)
    first_mask = obs.apply(x, (0,) * 5, 96, obs.Policy("conditional", 0.26, 7))
    x[96:] = -1.0e3
    second = obs.apply(x, (0,) * 5, 96, obs.Policy("conditional", 0.26, 7))
    assert np.array_equal(first_mask[:96], second[:96], equal_nan=True)
    assert np.isfinite(second).all(0).sum() == 1
    assert np.isnan(second[:96]).any()
    assert obs.context_key(x[:96], 1 - y, 0, 2) != first
    with pytest.raises(ValueError, match="context"):
        obs.context_key(x, y, 0, 2)
    with pytest.raises(ValueError, match="observation"):
        obs.apply(x, (0,), 96, obs.Policy("random", 0.025, 7))
    with pytest.raises(ValueError, match="observation"):
        obs.apply(x, (0,) * 5, 96, obs.Policy("random", 0.9, 7))


def test_six_percent_boundary_uses_hash_bytes_in_frozen_order(obs: Any) -> None:
    assert obs.variant(f"{136:064x}") == obs.Policy("conditional", 0.26, 11568936347863048474)
    assert obs.variant(f"{144:064x}") is None
