"""Independent distances and typed contracts for bounded observed-data audits."""

import json
from dataclasses import replace
from typing import Any

import pytest
import torch

from r0.modules import generation as g
from r0.modules import priors as p


def task(task_id: int = 0):
    recipe = p.LinearRecipe(
        rows=16, context_rows=8, features=1, signal_features=1, active_features=1
    )
    result = p.generate_task(recipe, seed=81, task_id=task_id)
    return replace(
        result, inputs=torch.zeros_like(result.inputs), targets=torch.zeros_like(result.targets)
    )


def test_literal_tolerance_boundary_and_nontransitive_pairs() -> None:
    a = task()
    b = replace(a, episode_id="b", inputs=a.inputs + 0.5)
    c = replace(a, episode_id="c", inputs=a.inputs + 1.0)
    report = g.near_duplicate_report([a, b, c], atol=0.5, rtol=0.0)
    assert report["compared_pairs"] == 3
    assert report["near_duplicate_pairs"] == 2
    assert [(x["left"], x["right"]) for x in report["pairs"]] == [(0, 1), (1, 2)]
    assert report["exact_duplicate_pairs"] == 0
    assert report["tasks_with_near_neighbor"] == 3
    assert report["mechanism_equivalence"] == "NOT_MEASURED"
    json.dumps(report, allow_nan=False)


def test_exact_duplicates_identity_independent_but_split_sensitive() -> None:
    a = task()
    b = replace(a, episode_id="other", source_task_id="other")
    report = g.near_duplicate_report([a, b], atol=0.0, rtol=0.0)
    assert report["exact_duplicate_pairs"] == 1
    changed = replace(b, context_indices=b.query_indices, query_indices=b.context_indices)
    report = g.near_duplicate_report([a, changed], atol=100.0, rtol=0.1)
    assert report["compatible_pairs"] == 0
    assert report["near_duplicate_pairs"] == 0


def test_categorical_and_count_codes_are_exact_even_with_large_tolerance() -> None:
    for feature in (p.TrainingFeature("categorical", ("a", "b")), p.TrainingFeature("count")):
        a = replace(task(), feature_schema=(feature,))
        b = replace(a, inputs=a.inputs + 1)
        assert g.near_duplicate_report([a, b], atol=10.0, rtol=0.5)["near_duplicate_pairs"] == 0


def test_symmetric_relative_tolerance_and_extreme_values() -> None:
    a = replace(task(), inputs=torch.full((16, 1), 100.0, dtype=torch.float64))
    b = replace(a, inputs=torch.full_like(a.inputs, 101.0))
    assert g.near_duplicate_report([a, b], atol=0.0, rtol=0.01)["near_duplicate_pairs"] == 1
    assert g.near_duplicate_report([b, a], atol=0.0, rtol=0.01)["near_duplicate_pairs"] == 1
    a = replace(a, inputs=torch.full_like(a.inputs, 1e308))
    b = replace(a, inputs=-a.inputs)
    report = g.near_duplicate_report([a, b], atol=1e308, rtol=0.0)
    assert report["near_duplicate_pairs"] == 0
    json.dumps(report, allow_nan=False)


def test_missingness_is_exact_and_nonfinite_targets_rejected() -> None:
    a = task()
    values = a.inputs.clone()
    values[0, 0] = float("nan")
    a = replace(a, inputs=values, missing_mask=torch.isnan(values))
    assert g.near_duplicate_report([a, a], atol=0.0, rtol=0.0)["exact_duplicate_pairs"] == 1
    assert g.near_duplicate_report([a, task()], atol=10.0, rtol=0.0)["compatible_pairs"] == 0
    with pytest.raises(ValueError, match="finite"):
        g.near_duplicate_report([replace(task(), targets=task().targets + float("inf"))])


def test_admission_never_silently_truncates_or_accepts_invalid_controls() -> None:
    with pytest.raises(ValueError, match="task limit"):
        g.near_duplicate_report([task(), task()], max_tasks=1)
    with pytest.raises(ValueError, match="byte limit"):
        g.near_duplicate_report([task()], max_bytes=1)
    invalid: tuple[dict[str, Any], ...] = (
        {"atol": -1},
        {"rtol": float("nan")},
        {"max_tasks": True},
        {"max_tasks": 1025},
        {"rtol": 1.0},
    )
    for kwargs in invalid:
        with pytest.raises(ValueError, match="near-duplicate"):
            g.near_duplicate_report([], **kwargs)


def test_representable_boundary_and_classification_labels() -> None:
    a = replace(task(), inputs=task().inputs + 1.0)
    b = replace(a, inputs=a.inputs + 0.5)
    assert g.near_duplicate_report([a, b], atol=0.5, rtol=0.0)["near_duplicate_pairs"] == 1
    a = replace(
        a, task_type="binary", classes=("a", "b"), targets=torch.zeros(16, dtype=torch.int64)
    )
    b = replace(a, targets=a.targets + 1)
    assert g.near_duplicate_report([a, b], atol=100.0, rtol=0.5)["near_duplicate_pairs"] == 0
