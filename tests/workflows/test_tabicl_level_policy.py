"""An opt-in level allocation leaves all other graph inputs unchanged."""

import sys
from collections import Counter
from dataclasses import replace
from importlib import import_module
from pathlib import Path
from types import ModuleType

import pytest


@pytest.fixture
def policy(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    monkeypatch.setattr(sys, "path", [str(Path(__file__).parents[2] / "scripts"), *sys.path])
    return import_module("mixture367.level_policy")


def test_only_categorical_level_counts_change(policy: ModuleType) -> None:
    base = import_module("mixture367.coverage_policy")
    counts: Counter[int] = Counter()
    unchanged = 0
    for i in range(59904, 60000):
        before = base.request(i, 0)
        after = policy.request(i, 0)
        assert before == replace(after, levels=before.levels)
        assert after == policy.request(i, 0)
        assert policy.request(i, 127) == replace(after, seed=after.seed + 127, attempt=127)
        categorical = sum(k > 0 for k in before.levels)
        assert sum(k > 32 for k in after.levels) == min(8, (categorical + 3) // 4)
        for old, new in zip(before.levels, after.levels, strict=True):
            if new != old:
                assert 2 <= old <= 32
                assert new in (64, 128, 256, 512)
                counts[new] += 1
        if before == after:
            unchanged += 1
        if not categorical:
            assert before == after
    assert 24 <= unchanged < 48
    assert set(counts) == {64, 128, 256, 512}


def test_level_requests_reject_invalid_addresses(policy: ModuleType) -> None:
    for i, retry in [(False, 1), (-1, 0), (80000, 0), (1, True), (42, -1), (70200, 256)]:
        with pytest.raises(ValueError, match="address"):
            policy.request(i, retry)


def test_pilot_covers_the_original_design(policy: ModuleType) -> None:
    rows = [policy.request(i, 0) for i in policy.PILOT]
    assert list(policy.PILOT) == list(range(59904, 60000))
    assert len({q.slot for q in rows}) == 96
    assert Counter(q.task for q in rows) == {"binary": 32, "multiclass": 32, "regression": 32}
    assert sorted(Counter((q.task, q.band, bool(q.rate)) for q in rows).values()) == [4] * 24
    assert sum(q.rare for q in rows) == 16
    assert sum(q.hard for q in rows) == 8
    assert sum(bool(q.quarters) for q in rows) == 72
