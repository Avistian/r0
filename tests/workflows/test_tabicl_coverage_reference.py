"""The earlier synthetic comparison and the new learner inputs have different roles."""

import sys
from importlib import import_module
from pathlib import Path
from types import ModuleType

import pytest


@pytest.fixture
def walk(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    root = Path(__file__).parents[2]
    paths = [
        "docs/verification/issue367/tabicl",
        "scripts/mixture366",
        "scripts/mixture367",
        "scripts",
    ]
    monkeypatch.setattr(sys, "path", [*(str(root / p) for p in paths), *sys.path])
    return import_module("walkthrough_reference")


def test_catalogue_counts_require_five_tables_in_the_correct_bin(walk: ModuleType) -> None:
    targets = {
        "TabArena": [(3, (1, 2)), (3, (1, 2)), (3, (1, 4)), (3, (0, 2))],
        "CC18": [(2, (1, 0)), (2, (1, 1))],
    }
    row = {"features": {"width": 8, "missing": 0.0}, "classes": 2}
    assert walk.catalogue_counts([row] * 8, 4, targets) == {"TabArena": 0, "CC18": 0}
    assert walk.catalogue_counts([row] * 8, 5, targets) == {"TabArena": 2, "CC18": 1}
    with pytest.raises(ValueError, match="sample"):
        walk.catalogue_counts([row] * 8, 9, targets)


def test_reference_audit_preserves_primary_and_lower_deciles(walk: ModuleType) -> None:
    row = {"clf": 0.85, "reg": 0.8, "clf_q10": 0.85, "reg_q10": 0.8}
    assert walk.pass_shape(row)
    for k in row:
        assert not walk.pass_shape(dict(row, **{k: row[k] - 0.000001}))
    with pytest.raises(ValueError, match="coverage"):
        walk.pass_shape(dict(row, clf_q10=float("nan")))


def test_repeated_or_mismatched_comparison_inputs_fail(walk: ModuleType) -> None:
    row = {"accepted": True, "identity": "a", "task": "regression", "sha256": "one"}
    other = dict(row, identity="b", sha256="two")
    walk.disjoint([row, other], {"prior"})
    for key in ("identity", "sha256"):
        with pytest.raises(ValueError, match="repeated"):
            walk.disjoint([row, dict(other, **{key: row[key]})], set())
    with pytest.raises(ValueError, match="overlap"):
        walk.disjoint([row, other], {"two"})
