"""Local verification for coverage_width."""

import sys
from importlib import import_module
from pathlib import Path
from types import ModuleType

import pytest


@pytest.fixture
def study(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    root = Path(__file__).parents[2]
    paths = [
        "docs/verification/issue367/tabicl",
        "scripts/mixture366",
        "scripts/mixture367",
        "scripts",
    ]
    monkeypatch.setattr(sys, "path", [*(str(root / p) for p in paths), *sys.path])
    return import_module("coverage_width")


def test_only_wide_nonbinary_draws_in_unoccupied_ranges(study: ModuleType) -> None:
    policy = import_module("mixture367.coverage_policy")
    starts = [s for part in range(2) for s in study.positions(part)]
    indices = [i for start in starts for i in (start, start + 1)]
    assert len(set(indices)) == len(indices) == 512
    assert min(indices) >= 480
    assert max(indices) < 9600
    rows = [policy.request(i, 0) for i in indices]
    assert all(r.band == 3 and r.width > 64 for r in rows)
    assert sum(r.task == "regression" for r in rows) == 256
    assert [sum(r.classes == k for r in rows) for k in range(3, 11)] == [32] * 8
    assert sum(r.mode == "none" for r in rows) == 256
    with pytest.raises(ValueError, match="part"):
        study.positions(2)
