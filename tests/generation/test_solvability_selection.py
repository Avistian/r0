"""Literal skill/bin arithmetic and independent categorical-draw custody checks."""

import copy
import json
from dataclasses import asdict, replace
from typing import Any

import pytest
import torch

from r0.modules import generation as g
from r0.modules import priors as p


def plan(draws: int = 12) -> g.SolvabilitySelectionPlan:
    protocol = g.LearningCurveProtocol(
        train_sizes=(4,), validation_rows=2, repeats=1, max_rows=8, forest_trees=2, forest_depth=2
    )
    return g.SolvabilitySelectionPlan(
        protocol, "forest", 4, (0.25, 0.5), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), draws
    )


def report(loss: float, constant: float = 0.5) -> dict[str, Any]:
    return dict(
        protocol=asdict(plan().protocol),
        status="available",
        reason=None,
        loss_definition="squared_error / (holdout_variance_floor + squared_error)",
        folds=[
            dict(
                repeat=0,
                train_size=4,
                status="available",
                fit_rows=[0, 1, 2, 3],
                holdout_rows=[4, 5],
                losses=dict(constant=[constant] * 2, forest=[loss] * 2),
            )
        ],
    )


def test_literal_skill_cutoff_ties_and_all_draw_denominators() -> None:
    reports = (report(0.5), report(0.375), report(0.25))
    result = g.select_solvability_reports(reports, ("low", "middle", "high"), plan(64), seed=1)
    assert tuple(p.skill for p in result.probes) == (0.0, 0.25, 0.5)
    assert tuple(p.category for p in result.probes) == ("low", "moderate", "high")
    assert result.probabilities == pytest.approx((1 / 3, 1 / 3, 1 / 3))
    assert len(result.draws) == 64
    assert len(set(result.selected_indices)) == len(result.selected_indices) == 3
    assert sum(d.status == "unfilled-category" for d in result.draws) == 61
    assert result.status == "partial"


def test_empty_category_does_not_change_category_draws_or_renormalize() -> None:
    reports = (report(0.5), report(0.375), report(0.25))
    complete = g.select_solvability_reports(reports, ("a", "b", "c"), plan(), seed=2)
    missing = g.select_solvability_reports((reports[0], reports[2]), ("a", "c"), plan(), seed=2)
    assert tuple(d.category for d in complete.draws) == tuple(d.category for d in missing.draws)
    assert missing.probabilities == complete.probabilities
    assert all(d.status == "unfilled-category" for d in missing.draws if d.category == "moderate")
    assert any(d.category == "moderate" for d in missing.draws)


def test_zero_baseline_and_incomplete_repeats_are_not_low_solvability() -> None:
    result = g.select_solvability_reports((report(0.0, 0.0),), ("constant",), plan(), seed=0)
    assert result.probes[0].reason == "zero_constant_loss_skill_undefined"
    assert result.probes[0].category is None
    assert not result.selected_indices
    repeated = replace(plan(), protocol=replace(plan().protocol, repeats=2))
    incomplete = report(0.2)
    incomplete["protocol"] = asdict(repeated.protocol)
    result = g.select_solvability_reports((incomplete,), ("partial",), repeated, seed=0)
    assert result.probes[0].reason == "incomplete_requested_repeats"


def test_receipt_reconstruction_and_no_trust_in_summary_scores() -> None:
    reports = (report(0.1),)
    reports[0]["summary"] = {"4": {"forest": {"mean_loss": 9999}}}
    selected = g.select_solvability_reports(reports, ("case",), plan(), seed=9)
    assert selected.probes[0].skill == pytest.approx(0.8)
    raw = json.loads(json.dumps(asdict(selected)))
    assert g.solvability_selection_from_dict(raw, reports, ("case",)) == selected
    raw["probabilities"][0] += 0.1
    with pytest.raises(ValueError, match="differs"):
        g.solvability_selection_from_dict(raw, reports, ("case",))
    forged = copy.deepcopy(reports)
    forged[0]["folds"][0]["losses"]["forest"][0] += 0.2
    with pytest.raises(ValueError, match="differs"):
        g.solvability_selection_from_dict(asdict(selected), forged, ("case",))


def test_real_shared_curve_query_label_invariance_and_overlap_custody() -> None:
    task = p.generate_task(
        p.LinearRecipe(rows=32, context_rows=24, features=2, signal_features=2, active_features=2),
        seed=7,
        task_id=1,
    )
    protocol = g.LearningCurveProtocol(
        train_sizes=(8,), validation_rows=8, repeats=1, max_rows=24, forest_trees=2, forest_depth=2
    )
    controls = replace(plan(), protocol=protocol, train_size=8)
    original = g.probe_learning_curve(task, protocol)
    targets = task.targets.clone()
    targets[task.query_indices] = float("nan")
    changed = g.probe_learning_curve(replace(task, targets=targets), protocol)
    assert original == changed
    assert g.select_solvability_reports(
        (original,), ("task",), controls, seed=3
    ) == g.select_solvability_reports((changed,), ("task",), controls, seed=3)
    overlapping = replace(task, query_indices=torch.tensor([int(task.context_indices[0])]))
    refused = g.probe_learning_curve(overlapping, protocol)
    result = g.select_solvability_reports((refused,), ("invalid",), controls, seed=3)
    assert result.probes[0].report_reason == "overlapping_context_query"
    assert result.probes[0].status == "unavailable"
    assert not result.selected_indices


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("draws", True),
        ("cutoffs", (0.5, 0.25)),
        ("logit_scales", (-1.0, 0.0, 0.0)),
        ("model", "constant"),
        ("train_size", 5),
    ],
)
def test_invalid_policy_is_refused(field: str, value: Any) -> None:
    with pytest.raises(ValueError, match="explicit bounded"):
        replace(plan(), **{field: value})


def test_overlap_or_bool_fold_ids_and_duplicate_candidates_are_refused() -> None:
    invalid = report(0.2)
    invalid["folds"][0]["holdout_rows"] = [0, 5]
    result = g.select_solvability_reports((invalid,), ("case",), plan(), seed=0)
    assert result.probes[0].reason == "overlapping_fit_holdout"
    with pytest.raises(ValueError, match="identities"):
        g.select_solvability_reports((report(0.2), report(0.3)), ("same", "same"), plan(), seed=0)
