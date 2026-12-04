"""Hand-checkable topology and occupancy statistics, separate from generator labels."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from r0.modules import priors as p

ROOT = Path(__file__).parents[1]
SPEC = importlib.util.spec_from_file_location(
    "tree_metrics", ROOT / "scripts/tree_diversity/metrics.py"
)
assert SPEC
assert SPEC.loader
METRICS = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(METRICS)


def forest(name: str) -> p.RecursiveForest:
    return p.recursive_forest_from_dict(
        json.loads((ROOT / f"tests/fixtures/tree_extremes/{name}.json").read_text())["forest"]
    )


def test_stump_paths_entropy_empty_leaves_and_boundary() -> None:
    f = forest("boundary-stump")
    report = METRICS.measure(f, np.array([[0.24, 0.0], [0.25, 99.0], [0.26, 0.0], [0.9, 0.0]]))
    tree = report["trees"][0]
    assert tree["realized_depth"] == 1
    assert tree["leaf_count"] == 2
    assert tree["leaf_counts"] == {1: 2, 2: 2}
    assert tree["leaf_entropy_bits"] == tree["path_entropy_bits"] == 1.0
    assert tree["split_feature_counts"] == {0: 1}
    assert tree["boundary_eligible"] == tree["boundary_crossed"] == 1
    assert report["paths_match"]
    assert report["outputs_match"]
    one = METRICS.measure(f, np.array([[0.0, 0.0], [0.1, 0.0]]))["trees"][0]
    assert one["empty_leaves"] == 1
    assert one["leaf_entropy_bits"] == 0.0


def test_constant_has_no_boundary_and_undefined_empty_entropy() -> None:
    report = METRICS.measure(forest("constant-stump"), np.zeros((4, 1)))
    assert report["trees"][0]["boundary_requested"] == 0
    assert report["trees"][0]["leaf_count"] == 1
    assert report["trees"][0]["leaf_entropy_bits"] == 0.0
    assert METRICS.entropy([]) is None
    assert METRICS.entropy([1, 3]) == pytest.approx(0.8112781244591328)
