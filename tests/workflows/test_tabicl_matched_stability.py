"""Local verification for matched_stability."""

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
    return import_module("matched_stability")


def _sample(reduction: float, simple: float) -> dict[str, float]:
    loss = 1 - reduction
    return dict(loss=loss, baseline=1.0, reduction=1 - loss, split=simple)


def test_failed_third_check_changes_the_diagnostic_only(study: ModuleType) -> None:
    initial = [_sample(0.06, 0.81), _sample(0.08, 0.88)]
    good = [*initial, _sample(0.05, 0.81)]
    bad = [*initial, _sample(-0.2, 0.02)]
    assert study.probes.aggregate(good) == study.probes.aggregate(bad)
    report = study.stability([good, bad])
    assert report["tables"] == 2
    assert report["simple"]["selected"] == 2
    assert report["simple"]["confirmed"] == 1
    assert report["useful"]["confirmed"] == 1
    assert report["hard"]["confirmed"] == 1
    assert report["hard"]["third"] == 1
    assert report["hard"]["share"] == 0.5
    assert report["third_nonpositive"] == 1


def test_no_signal_cannot_confirm_hard_examples(study: ModuleType) -> None:
    empty = dict(loss=0.0, baseline=0.0, reduction=None, split=None)
    summary = study.stability([[_sample(0.04, 0), _sample(0.1, 0), empty]])
    assert summary["third_undefined"] == 1
    assert summary["hard"]["confirmed"] == 0
    assert summary["simple"]["share"] is None
    assert summary["median_absolute_shift"] is None


def test_disagreement_with_a_retained_reduction_raises(study: ModuleType) -> None:
    sample = _sample(0.08, 0.81)
    with pytest.raises(ValueError, match="reduction"):
        study.stability([[sample, sample, dict(sample, reduction=0.25)]])


def test_a_substitution_needs_the_same_task_and_category_presence(study: ModuleType) -> None:
    def one(width: int, categorical: int) -> dict[str, object]:
        features = dict(width=width, missing=0.0)
        obs = dict(
            effective="binary", minority=307, categorical=categorical, classes=2, features=features
        )
        return dict(obs=obs, primary=dict(reduction=0.15))

    pair = study.distance(one(8, 2), one(16, 8))
    assert pair["log2_width"] == pytest.approx(1.0)
    assert pair["categorical_fraction"] == pytest.approx(0.25)
    with pytest.raises(ValueError, match="matched"):
        study.distance(one(8, 0), one(16, 8))
