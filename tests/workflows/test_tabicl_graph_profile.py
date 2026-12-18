"""The number of supported levels after selection can differ from a requested ceiling."""

import sys
from importlib import import_module
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest


@pytest.fixture
def profile(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    root = Path(__file__).parents[2]
    paths = ["docs/verification/issue367/tabicl", "scripts/mixture367", "scripts"]
    monkeypatch.setattr(sys, "path", [*(str(root / p) for p in paths), *sys.path])
    return import_module("graph_profile")


def test_keeps_removed_columns_and_failed_attempts_in_the_denominator(profile: ModuleType) -> None:
    a = SimpleNamespace(classes=2, attempt=0, levels=(2, 0, 9, 64, 0, 10))
    b = SimpleNamespace(classes=2, attempt=4, levels=(320, 3, 0))
    c = SimpleNamespace(classes=0, attempt=1, levels=(320, 0))
    results = profile.describe(
        [
            (dict(kept=[0, 1, 3, 5], levels=[2, 0, 8, 10]), a),
            (dict(kept=[1, 2], levels=[3, 0]), b),
            (dict(kept=[0], levels=[132]), c),
        ]
    )
    assert results["columns"] == 7
    assert results["categorical"] == 5
    assert results["above_32"] == 1
    assert results["attempts"] == 8
    assert results["classes"][2] == dict(
        tables=2, proposals=6, first=1, maximum=5, with_categories=2, with_above_32=0
    )
    assert results["classes"][0]["with_above_32"] == 1
    assert results["levels"]["continuous"] == {"dropped": 2, "continuous": 2}
    assert results["levels"]["2-9"] == {"dropped": 1, "two": 1, "3-9": 1}
    assert results["levels"]["10-32"] == {"10-32": 1}
    assert results["levels"]["64"] == {"3-9": 1}
    assert results["levels"]["320"] == {"129-256": 1, "dropped": 1}


@pytest.mark.parametrize(
    ("kept", "levels"),
    [([1], [1]), ([1], [4]), ([0], [3]), ([0, 0], [0, 0]), ([0], []), ([-1], [2]), ([1], [0])],
)
def test_inconsistent_request_fails(
    profile: ModuleType, kept: list[int], levels: list[int]
) -> None:
    req = SimpleNamespace(classes=2, attempt=2, levels=(0, 3))
    with pytest.raises(ValueError, match="different retained features"):
        profile.describe([(dict(kept=kept, levels=levels), req)])


def test_counts_are_checked_against_the_independent_loader_audit(profile: ModuleType) -> None:
    req = SimpleNamespace(classes=4, attempt=0, levels=(320, 8))
    records = [(dict(kept=[0, 1], levels=[302, 3]), req)]
    counts = dict(tables=1, features=2, categorical_features=2, categorical_tables=1, above_32=1)
    stats = profile.reconcile(records, counts)
    assert stats["levels"]["320"] == {"257+": 1}
    for key in counts:
        with pytest.raises(ValueError, match="inconsistent"):
            profile.reconcile(records, {**counts, key: 0})


def test_offline_audit_preserves_order_and_surfaces_the_first_bad_source(
    profile: ModuleType,
) -> None:
    pool = import_module("graph_pool")
    values = ["30", "2", "16", "2", "not-an-integer"]
    for workers in (1, 2):
        iterator = pool.ordered(int, values, workers)
        assert [next(iterator) for _ in range(4)] == [30, 2, 16, 2]
        with pytest.raises(ValueError, match="not-an-integer"):
            next(iterator)
    with pytest.raises(ValueError, match="positive"):
        list(pool.ordered(int, values, 0))


def test_binary_imbalance_uses_actual_four_supports_not_pooled_fraction(
    profile: ModuleType,
) -> None:
    signal = import_module("graph_signal")
    for n, expected in ((4, 4), (612, 4), (613, 3), (615, 1), (616, 0), (1536, 0)):
        y = np.asarray([1] * n + [0] * (3072 - n))
        assert signal.rare_windows(y) == expected
        assert signal.rare_windows(1 - y) == expected
    with pytest.raises(ValueError, match="binary"):
        signal.rare_windows(np.arange(3072) % 3)


def test_signal_counts_each_physical_table_once(profile: ModuleType) -> None:
    signal = import_module("graph_signal")
    rows = [
        dict(
            task="binary",
            rare=x,
            score=0.1,
            has_categories=c,
            drop_categories=drop,
            has_numbers=True,
            drop_numbers=0.08,
            has_above_32=False,
            drop_above_32=0.0,
        )
        for x, c, drop in [(4, False, 0.0), (4, True, 0.3), (1, True, 0.23), (0, True, 0.08)]
    ]
    rows.append(dict(task="regression"))
    result = signal.binary_groups(rows)
    assert result["below_20pct"] == 9
    assert result["categorical_below_20pct"] == 5
    assert result["all_four"]["tables"] == 2
    assert result["all_four"]["categories"]["mean_drop"] == pytest.approx(0.3)
    assert result["some"]["tables"] == 1
    assert result["none"]["tables"] == 1
