"""Standalone direct forests retain original row ownership and source variants."""

import json
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pytest
import torch

from r0.modules import generation as g
from r0.modules import priors as p
from r0.modules.generation.lib.requests import record_matches


def recipe(
    source: str = "mitra-prose-v1", lifecycle: str = "frozen-function", task: str = "regression"
) -> p.DirectForestRecipe:
    plan = p.RecursiveForestPlan(
        input_width=3,
        intervals=((-3.0, 3.0),) * 3,
        estimators=2,
        max_depth=2,
        task=task,
        source=source,
        lifecycle=lifecycle,
        populations=16 if lifecycle == "fresh-forest-per-row" else 1,
        leaf_mean=() if task == "classification" else (0.0,),
        leaf_scale=() if task == "classification" else (1.0,),
        classes=3 if task == "classification" else 0,
        class_assignment=(
            "random-start-cycle" if source == "mitra-prose-v1" else "zero-start-cycle"
        )
        if task == "classification"
        else "none",
        tie_break="smallest" if task == "classification" else "none",
    )
    return p.DirectForestRecipe(
        plan, p.MixedFeaturePlan(categorical_fraction=(0.5, 0.5)), rows=16, context_rows=8
    )


@pytest.mark.parametrize("source", ["mitra-prose-v1", "mitra-algorithm4-v1"])
@pytest.mark.parametrize("lifecycle", ["frozen-function", "fresh-forest-per-row"])
@pytest.mark.parametrize("kind", ["regression", "classification"])
def test_source_variants_native_predictions_and_original_row_binding(
    source: str, lifecycle: str, kind: str
) -> None:
    request = recipe(source, lifecycle, kind)
    task = p.generate_task(request, seed=28, task_id=2)
    realized = p.recipe_from_dict(json.loads(task.recipe_json)["recipe"])
    assert isinstance(realized, p.RealizedDirectForestRecipe)
    assert len(realized.forest.forests) == (16 if lifecycle == "fresh-forest-per-row" else 1)
    expected: list[float] = []
    for i, x in enumerate(task.inputs.numpy()):
        forest = realized.forest.forests[i if lifecycle == "fresh-forest-per-row" else 0]
        leaves: list[p.RecursiveTreeNode] = []
        for tree in forest.trees:
            node = tree.nodes[0]
            while node.left != -1:
                node = tree.nodes[node.left if x[node.feature] <= node.threshold else node.right]
            leaves.append(node)
        if kind == "classification":
            labels = [node.label for node in leaves if node.label is not None]
            expected.append(float(min(set(labels), key=lambda c: (-labels.count(c), c))))
        else:
            expected.append(sum(node.value[0] for node in leaves) / len(leaves))
    np.testing.assert_allclose(task.targets.numpy(), expected, rtol=1e-14, atol=1e-14)
    assert task.probabilities is None
    assert task.episode().task_type == request.task.task_type
    assert sum(f.kind == "categorical" for f in task.feature_schema) == 2
    changed = p.generate_task(
        replace(realized, request=replace(request, split=1, context_rows=4)), seed=28, task_id=2
    )
    assert changed.source_task_id == task.source_task_id
    assert changed.episode_id != task.episode_id
    assert torch.equal(changed.targets, task.targets)
    replay = p.generate_task(realized, seed=28, task_id=2)
    assert replay.recipe_json == task.recipe_json
    assert torch.equal(replay.inputs, task.inputs)
    assert torch.equal(replay.targets, task.targets)


def test_archive_resume_and_strict_identity(tmp_path: Path) -> None:
    request = recipe(lifecycle="fresh-forest-per-row", task="classification")
    run = g.RunRequest(request, seed=28, count=2, max_seconds=60, max_bytes=64000000)
    assert g.run_generation(run, tmp_path).completed == 2
    assert g.run_generation(run, tmp_path).attempted == 0
    tasks = [t for path in tmp_path.rglob("data-*.zip") for t in g.load_group(path)]
    assert len(tasks) == 2
    assert tasks[0].source_task_id != tasks[1].source_task_id
    task = p.generate_task(request, seed=28, task_id=0)
    record = json.loads(task.recipe_json)
    assert record_matches(record, run, 0)
    frozen = p.recipe_from_dict(record["recipe"])
    with pytest.raises(ValueError, match="identity"):
        p.generate_task(frozen, seed=28, task_id=1)
    record["recipe"]["seed"] = 29
    with pytest.raises(ValueError, match="identity"):
        p.recipe_from_dict(record["recipe"])
    g.CoveragePlan((g.CoverageStratum("direct", replace(run, count=1)),), 2)
    with pytest.raises(ValueError, match="independent-source"):
        g.CoveragePlan((g.CoverageStratum("frozen", replace(run, recipe=frozen, count=1)),), 2)


def test_lifecycle_and_resource_admission() -> None:
    request = recipe()
    assert p.recipe_from_dict(json.loads(json.dumps(asdict(request)))) == request
    with pytest.raises(ValueError, match="ownership"):
        replace(
            request, plan=replace(request.plan, lifecycle="fresh-forest-per-row", populations=2)
        )
    with pytest.raises(p.GenerationResourceError, match="limit"):
        g.RunRequest(request, 28, 1, 60, 8000000, causal_limits=p.CausalLimits(parameters=1000))
    with pytest.raises(ValueError, match="CPU"):
        g.RunRequest(request, 28, 1, 60, 8000000, device="cuda")


def test_population_row_tamper_and_combined_budget_are_rejected() -> None:
    request = recipe(lifecycle="fresh-forest-per-row")
    task = p.generate_task(request, seed=28, task_id=1)
    raw = json.loads(task.recipe_json)["recipe"]
    raw["population"]["inputs"].reverse()
    with pytest.raises(ValueError, match="custody"):
        p.recipe_from_dict(raw)
    forest = request.plan.admit(request.limits, request.raw_limits)
    features = request.features.admit(request.rows, request.plan.input_width, request.limits)
    cap = max(forest["parameters"], features["parameters"])
    # Each component fits independently; their simultaneous residency does not.
    limits = p.CausalLimits(parameters=cap)
    request.plan.admit(limits, request.raw_limits)
    request.features.admit(request.rows, request.plan.input_width, limits)
    with pytest.raises(p.GenerationResourceError, match="combined"):
        replace(request, limits=limits)
