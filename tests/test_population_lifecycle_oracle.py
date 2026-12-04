"""Literal row ownership, threshold equality and first-tree tie expectations."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

from r0.modules import priors as p


def load():
    path = Path(__file__).resolve().parents[1] / "scripts/verify_population_lifecycle/oracle.py"
    spec = importlib.util.spec_from_file_location("population_lifecycle_oracle", path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_literal_leaf_traversal_preserves_threshold_equality_and_row_ownership():
    split = p.RecursiveTreeNode(0, 0.0, (-1.0, 1.0), 0, left=1, right=2)
    left = p.RecursiveTreeNode(0, 0.0, (-1.0, 0.0), 1, value=(2.0,))
    right = p.RecursiveTreeNode(0, 0.0, (0.0, 1.0), 1, value=(9.0,))
    first = p.RecursiveForest(1, (p.RecursiveTree((split, left, right)),))
    constant = p.RecursiveTreeNode(0, 0.0, (-1.0, 1.0), 0, value=(-5.0,))
    second = p.RecursiveForest(1, (p.RecursiveTree((constant,)),))
    sample = SimpleNamespace(forests=(first, first, second))
    assert load().forest_values(sample, ((0.0,), (0.1,), (0.1,))).tolist() == [2.0, 9.0, -5.0]


def test_literal_class_tie_uses_first_tree_not_smallest_label():
    trees = tuple(
        p.RecursiveTree((p.RecursiveTreeNode(0, 0.0, (-1.0, 1.0), 0, label=label),))
        for label in (2, 0)
    )
    forest = p.RecursiveForest(1, trees, task="classification", classes=3, tie_break="first-tree")
    assert load().forest_values(SimpleNamespace(forests=(forest,)), ((0.0,),)).tolist() == [2]
