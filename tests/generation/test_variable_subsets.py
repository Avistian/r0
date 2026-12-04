"""Variable-level selection retains refusals and uses independent context probes."""

import json
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import pytest
import torch

from r0.modules import generation as g
from r0.modules import priors as p


def source() -> p.FunctionalCausalRecipe:
    root = p.FunctionalCausalNode(
        (), p.FrozenLinearFunction(((1.0,),)), p.JointRootBase("gaussian", 1)
    )
    unrelated = p.FunctionalCausalNode(
        (), p.FrozenLinearFunction(((1.0,),)), p.JointRootBase("gaussian", 1)
    )
    child = p.FunctionalCausalNode((0,), p.FrozenLinearFunction(((2.0,),)))
    target = p.FunctionalCausalNode((2,), p.FrozenLinearFunction(((1.0,),)))
    return p.FunctionalCausalRecipe(
        p.LinearRecipe(rows=96, context_rows=64, features=1, signal_features=1, active_features=1),
        (root, unrelated, child, target),
        ((0, 0),),
        ((3, 0),),
    )


def plan(mode: str = "graph-aware", hops: int | None = 1) -> g.VariableSubsetPlan:
    protocol = g.LearningCurveProtocol(
        train_sizes=(16,),
        validation_rows=16,
        repeats=1,
        max_rows=128,
        forest_trees=4,
        forest_depth=3,
    )
    selection = (
        g.SolvabilitySelectionPlan(
            protocol,
            "linear",
            16,
            (0.1, 0.5),
            (0.0, 0.0, 0.0),
            (0.0, 0.0, 0.0),
            3,
        )
        if mode == "solvability-aware"
        else None
    )
    return g.VariableSubsetPlan(mode, 3, hops, 96, 64, selection)


CANDIDATES = (((0, 0),), ((1, 0),), ((2, 0),), ((3, 0),), ((99, 0),), ((0, 0), (0, 0)))


def test_literal_graph_distances_target_exclusion_and_refusal_custody() -> None:
    receipt = g.select_variable_subsets(source(), CANDIDATES, plan(), seed=4)
    assert tuple(c.graph_distances for c in receipt.candidates[:3]) == ((2,), (None,), (1,))
    assert receipt.selected_indices == (2,)
    assert receipt.unfilled == 2
    assert tuple(c.status for c in receipt.candidates) == (
        "refused",
        "refused",
        "eligible",
        "refused",
        "refused",
        "refused",
    )
    assert len(receipt.candidates) == len(CANDIDATES)
    assert receipt.candidates[3].reason is not None
    assert "target" in receipt.candidates[3].reason
    chosen = receipt.selected_recipes(source())[0]
    assert chosen.observed == ((2, 0),)
    assert chosen.task == source().task


def test_random_baseline_retains_disconnected_variables_and_seed_replay() -> None:
    receipt = g.select_variable_subsets(source(), CANDIDATES, plan("random", None), seed=4)
    assert set(receipt.selected_indices) == {0, 1, 2}
    assert receipt.unfilled == 0
    assert receipt == g.select_variable_subsets(source(), CANDIDATES, plan("random", None), seed=4)
    with pytest.raises(ValueError, match="identity"):
        receipt.selected_recipes(replace(source(), task=replace(source().task, rows=100)))


def test_solvability_uses_shared_context_probe_and_independent_geometry(tmp_path: Path) -> None:
    controls = plan("solvability-aware", None)
    receipt = g.select_variable_subsets(source(), CANDIDATES[:3], controls, seed=4)
    assert all(c.status == "probed" for c in receipt.candidates)
    assert receipt.solvability_json is not None
    selection = json.loads(receipt.solvability_json)
    assert len(selection["probes"]) == 3
    assert selection["probes"][0]["category"] == "high"
    assert selection["probes"][2]["category"] == "high"
    resized = replace(source(), task=replace(source().task, rows=150, context_rows=90, split=8))
    same = g.select_variable_subsets(resized, CANDIDATES[:3], controls, seed=4)
    assert tuple(c.probe_json for c in same.candidates) == tuple(
        c.probe_json for c in receipt.candidates
    )
    assert same.selected_indices == receipt.selected_indices
    # Every candidate is retained even if the category draw never chooses it.
    assert receipt.unfilled + len(receipt.selected_indices) == controls.draws
    for recipe in receipt.selected_recipes(source()):
        task = p.generate_task(recipe, seed=81, task_id=2)
        archive = tmp_path / (task.source_task_id + ".zip")
        g.save_group(archive, [(2, task)], max_bytes=1024**2)
        stored = next(g.load_group(archive))
        request = g.RunRequest(recipe, seed=81, start=2, count=1, max_seconds=30, max_bytes=1024**2)
        with g.OnlineDatasetStream(request) as stream:
            item = next(stream)
            assert torch.equal(item.task.inputs, stored.inputs)
            assert torch.equal(item.task.targets, stored.targets)
            stream.acknowledge(item.task_id, used_for_training=False)


def test_no_graph_eligible_candidates_produces_retained_empty_selection() -> None:
    receipt = g.select_variable_subsets(source(), (((1, 0),),), plan(), seed=4)
    assert receipt.selected_indices == ()
    assert receipt.unfilled == 3
    assert receipt.candidates[0].status == "refused"


@pytest.mark.parametrize(
    "change", [dict(draws=True), dict(max_graph_hops=-1), dict(calibration_rows=15)]
)
def test_invalid_policy_bounds(change: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match="bounded"):
        g.VariableSubsetPlan(**(asdict(plan()) | change))


def test_receipt_reconstruction_detects_changed_selected_indices() -> None:
    controls = plan()
    receipt = g.select_variable_subsets(source(), CANDIDATES, controls, seed=4)
    raw = json.loads(json.dumps(asdict(receipt)))
    assert (
        g.verify_variable_subset_selection(raw, source(), CANDIDATES, controls, seed=4) == receipt
    )
    raw["selected_indices"] = [0]
    with pytest.raises(ValueError, match="differs"):
        g.verify_variable_subset_selection(raw, source(), CANDIDATES, controls, seed=4)


def test_insufficient_context_is_retained_and_never_topped_up() -> None:
    controls = replace(plan("solvability-aware", None), calibration_context_rows=8)
    receipt = g.select_variable_subsets(source(), CANDIDATES[:3], controls, seed=4)
    assert receipt.solvability_json is not None
    evidence = json.loads(receipt.solvability_json)
    assert all(probe["status"] == "unavailable" for probe in evidence["probes"])
    assert len(evidence["probes"]) == 3
    assert receipt.selected_indices == ()
    assert receipt.unfilled == 3
