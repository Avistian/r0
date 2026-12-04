"""Standalone inspection preserves original row ownership and complete task custody."""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from r0.modules import generation as g
from r0.modules import priors as p


def request(lifecycle: str, classes: int = 0) -> p.DirectForestRecipe:
    plan = p.RecursiveForestPlan(
        source="r0-extension-v1",
        input_width=2,
        intervals=((-3.0, 3.0),) * 2,
        estimators=2,
        min_depth=1,
        max_depth=2,
        lifecycle=lifecycle,
        populations=16 if lifecycle == "fresh-forest-per-row" else 1,
        task="classification" if classes else "regression",
        classes=classes,
        leaf_mean=() if classes else (0.0,),
        leaf_scale=() if classes else (1.0,),
        class_assignment="random-start-cycle" if classes else "none",
        tie_break="smallest" if classes else "none",
    )
    return p.DirectForestRecipe(plan, rows=16, context_rows=8)


@pytest.mark.parametrize("lifecycle", ["frozen-function", "fresh-forest-per-row"])
@pytest.mark.parametrize("classes", [0, 3])
def test_saved_direct_forest_trace_uses_original_repeated_rows(
    lifecycle: str, classes: int, tmp_path: Path
) -> None:
    task = p.generate_task(request(lifecycle, classes), seed=29, task_id=4)
    path = tmp_path / "direct.zip"
    g.save_group(path, [(4, task)], max_bytes=8_000_000)
    loaded = next(g.load_group(path))
    rows = [15, 0, 15]
    graph = p.explain_generation(loaded, rows)
    assert graph["kind"] == "direct_forest"
    assert graph["rows"] == rows
    assert graph["signal_max_error"] == graph["target_max_error"] == 0
    realized = p.recipe_from_dict(json.loads(task.recipe_json)["recipe"])
    assert isinstance(realized, p.RealizedDirectForestRecipe)
    for member in range(2):
        expected_paths: list[list[int]] = []
        expected_values: list[list[float]] = []
        for row in rows:
            forest = realized.forest.forests[row if lifecycle == "fresh-forest-per-row" else 0]
            tree = forest.trees[member]
            route = [0]
            while tree.nodes[route[-1]].left != -1:
                node = tree.nodes[route[-1]]
                route.append(
                    node.left if task.inputs[row, node.feature] <= node.threshold else node.right
                )
            leaf = tree.nodes[route[-1]]
            expected_paths.append(route)
            if classes:
                assert leaf.label is not None
                expected_values.append([float(leaf.label)])
            else:
                expected_values.append(list(leaf.value))
        node = next(n for n in graph["nodes"] if n["id"] == f"direct-tree-{member}")
        assert node["parameters"]["paths"] == expected_paths
        np.testing.assert_array_equal(node["values"], expected_values)
    assert p.explain_generation(loaded, rows) == graph


@pytest.mark.parametrize(
    "field", ["inputs", "targets", "scores", "context_indices", "query_indices"]
)
def test_inspection_rejects_unselected_row_corruption(field: str) -> None:
    task = p.generate_task(request("fresh-forest-per-row"), seed=29, task_id=4)
    changed = getattr(task, field).clone()
    if field in ("context_indices", "query_indices"):
        changed[0], changed[1] = changed[1].clone(), changed[0].clone()
    elif changed.ndim == 2:
        changed[-1, 0] += 1
    else:
        changed[-1] += 1
    with pytest.raises(ValueError, match="direct forest task"):
        p.explain_generation(replace(task, **{field: changed}), [0])


@pytest.mark.parametrize("field", ["inputs", "scores", "context_indices"])
def test_inspection_rejects_equal_numeric_dtype_alias(field: str) -> None:
    task = p.generate_task(request("frozen-function"), seed=29, task_id=4)
    changed = getattr(task, field).to(
        torch.float32 if field != "context_indices" else torch.float64
    )
    with pytest.raises(ValueError, match="direct forest task"):
        p.explain_generation(replace(task, **{field: changed}), [0])


@pytest.mark.parametrize(
    "change", ["episode", "mechanism", "execution", "duplicate", "probabilities"]
)
def test_inspection_refuses_forged_source_metadata(change: str) -> None:
    task = p.generate_task(request("frozen-function"), seed=29, task_id=4)
    if change == "episode":
        task = replace(task, episode_id="forged")
    elif change == "mechanism":
        card = json.loads(task.mechanism_json)
        card["rng_policy"] = "forged"
        task = replace(task, mechanism_json=json.dumps(card))
    elif change == "probabilities":
        task = replace(task, probabilities=torch.ones((16, 1)))
    elif change == "execution":
        record = json.loads(task.recipe_json)
        record["execution"]["device"] = "cuda"
        task = replace(task, recipe_json=json.dumps(record))
    else:
        task = replace(task, recipe_json=task.recipe_json[:-1] + ',"seed":29}')
    with pytest.raises(ValueError, match="direct forest"):
        p.explain_generation(task, [0])


@pytest.mark.parametrize("rows", [[], [True], [-1], [16], [0] * 17])
def test_direct_inspection_row_and_resource_bounds(rows: list[int]) -> None:
    task = p.generate_task(request("frozen-function"), seed=29, task_id=4)
    with pytest.raises(ValueError, match="original row|select|invalid"):
        p.explain_generation(task, rows)
    with pytest.raises(ValueError, match="limit"):
        p.explain_generation(task, [0], limits=p.CausalLimits(parameters=1))
