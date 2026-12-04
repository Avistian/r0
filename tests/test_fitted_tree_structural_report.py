"""Backend routing boundary is a semantic distinction, including float32 rounding."""

import importlib.util
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pytest


def load() -> ModuleType:
    directory = Path(__file__).parents[1] / "scripts/tree_diversity"
    spec = importlib.util.spec_from_file_location("fitted_report", directory / "fitted.py")
    assert spec
    assert spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(directory))
    try:
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(str(directory))
    return module


def test_exact_threshold_backend_rule_and_rounded_neighbors() -> None:
    module = load()
    tree: dict[str, Any] = dict(
        left=[1, -1, -1], right=[2, -1, -1], features=[0, -1, -1], thresholds=[0.25, 0.0, 0.0]
    )
    row = np.array([0.25], dtype=np.float32)
    assert module.walk(tree, row, False) == [0, 1]
    assert module.walk(tree, row, True) == [0, 2]
    for strict in (False, True):
        report = module.tree_report(tree, [[0.0], [1.0]], strict)
        assert report["boundary_crossed"] == 1
        assert report["leaf_entropy_bits"] == 1.0
    tree["thresholds"][0] = 0.25000000001
    for strict in (False, True):
        assert module.tree_report(tree, [[0.0], [1.0]], strict)["boundary_crossed"] == 1


def test_retained_cyclic_tree_is_refused() -> None:
    module = load()
    tree: dict[str, Any] = dict(left=[0], right=[0], features=[0], thresholds=[0.0])
    with pytest.raises(ValueError, match="cyclic"):
        module.walk(tree, np.array([0.0], dtype=np.float32), False)
