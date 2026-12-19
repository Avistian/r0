"""Local verification for order_study."""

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
    return import_module("order_study")


@pytest.mark.parametrize("recipe", ["blend", "more", "pair", "search"])
def test_check_the_final_model_under_both_seeds(study: ModuleType, recipe: str) -> None:
    for seed, other in [("a", "b"), ("b", "a")]:
        key = f"v2-{recipe}-{seed}"
        label = "paper-" + key
        assert label in study.labels()
        assert label + "-step-2500" not in study.labels()
        spec = study.modal_reference.spec(key)
        info = dict(spec=spec, steps=10000, status="MEASURED")
        study.validate(label, info)
        with pytest.raises(ValueError, match="checkpoint"):
            study.validate(f"paper-v2-{recipe}-{other}", info)
        with pytest.raises(ValueError, match="checkpoint"):
            study.validate(label, dict(info, steps=5000, status="SEGMENT_COMPLETE"))


def test_keep_the_paired_historical_controls(study: ModuleType) -> None:
    labels = study.labels()
    assert "released" in labels
    for letter in ("a", "b"):
        assert f"paper-v2-10000-{letter}-step-2500" in labels
        assert f"paper-v2-10000-{letter}" in labels
        assert f"paper-v2-typed-{letter}" in labels
    assert len(labels) == len(set(labels)) == 17
