"""Local verification for feature_use."""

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
    return import_module("feature_use")


def test_matched_comparison_pairs_every_recipe_on_the_same_two_seeds(study: ModuleType) -> None:
    base = {"released": ["released"], "paper-v2-10000": ["paper-v2-10000-a", "paper-v2-10000-b"]}
    graphs = {**base, "paper-v2-typed": ["paper-v2-typed-a", "paper-v2-typed-b"]}
    assert study.predictor_families() == base
    assert study.predictor_families(include_typed=True) == graphs

    expected = dict(graphs)
    for name in ("blend", "more", "pair", "search"):
        family = f"paper-v2-{name}"
        expected[family] = [f"{family}-a", f"{family}-b"]
    assert study.predictor_families(include_matched=True) == expected
    assert study.predictor_families(include_typed=True, include_matched=True) == expected
