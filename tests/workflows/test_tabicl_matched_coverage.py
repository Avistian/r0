"""Local verification for matched_coverage."""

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
    return import_module("matched_coverage")


def test_exact_equal_size_probabilities_against_every_subset(study: ModuleType) -> None:
    from itertools import combinations

    for size in (1, 3, 5, 8):
        subsets = list(combinations(range(8), size))
        expected = [sum(min(s) < h for s in subsets) / len(subsets) for h in range(9)]
        assert study.probabilities(8, size).tolist() == pytest.approx(expected)
    with pytest.raises(ValueError, match="size"):
        study.probabilities(3, 4)


def test_weighted_hits_include_boundary_and_ignore_other_draws(study: ModuleType) -> None:
    import numpy as np

    candidates = np.arange(6).reshape(-1, 1)
    membership = np.array([[1, 0], [1, 0], [1, 1], [1, 1], [0, 1], [0, 1]])
    target = np.array([[0], [4]])
    radii = np.array([1.0, 1.0])
    actual = study.hit_counts(candidates, membership, target, radii)
    assert actual.tolist() == [[2, 0], [1, 3]]


def test_irrational_radius_rounding_does_not_drop_neighbors(study: ModuleType) -> None:
    import numpy as np

    points = np.array([[1.0, 1.0, 1.0], [2.0, 2.0, 2.0], [3.0, 3.0, 3.0]])
    members = np.ones((3, 1), dtype=np.int32)
    radii = np.full(3, np.sqrt(3))
    assert study.hit_counts(points, members, points, radii).tolist() == [[2], [3], [2]]
    smaller = np.nextafter(radii, 0)
    assert study.hit_counts(points, members, points, smaller).tolist() == [[1], [1], [1]]


def test_prefer_eligible_diverse_candidate_to_disallowed_leader(study: ModuleType) -> None:
    good = dict(score=0.8, violations=[])
    bad = dict(score=0.9, violations=["simple"])
    assert study.choose({"runner": good, "leader": bad}) == "runner"
    assert study.choose({"b": good, "a": good}) == "a"
    with pytest.raises(ValueError, match="eligible"):
        study.choose({"bad": bad})
