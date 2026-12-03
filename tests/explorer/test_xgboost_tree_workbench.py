"""Retained vector trees keep XGBoost strict float32 routing and original runtime inputs."""

import math
from pathlib import Path

import numpy as np
import pytest

from r0.modules import priors as p
from r0.modules.explorer import ExplorerSession
from r0.modules.explorer.lib.tree_response_view import inspect_tree_response
from r0.modules.explorer.lib.tree_workbench import inspect_tree_workbench
from r0.modules.priors.lib.xgboost_vector import FrozenXGBoostVector, XGBoostVectorTree


@pytest.mark.parametrize("objective", ["reg:squarederror", "binary:logistic"])
def test_vector_tree_float32_equality_right_and_real_additive_outputs(objective: str) -> None:
    tree = XGBoostVectorTree(
        (0, -1, -1),
        (0.25, 0.0, 0.0),
        (1, -1, -1),
        (2, -1, -1),
        (True, True, True),
        ((0.0,), (-2.0,), (3.0,)),
    )
    function = FrozenXGBoostVector(1, (0.5,), (tree, tree), objective=objective)
    recipe = p.FunctionalCausalRecipe(
        p.LinearRecipe(rows=16, context_rows=8, features=1, signal_features=1, active_features=1),
        (
            p.FunctionalCausalNode(
                (), p.FrozenLinearFunction(((1.0,),)), p.JointRootBase("gaussian", 1)
            ),
            p.FunctionalCausalNode((0,), function),
        ),
        ((0, 0),),
        ((1, 0),),
    )
    task = p.generate_task(recipe, seed=31, task_id=0)
    result = inspect_tree_response(
        task,
        row=0,
        component="recipe.nodes[1].function",
        axes=[{"index": 0, "low": 0.0, "high": 0.5}],
        points=3,
    )
    for point, output in zip(result["grid"], result["outputs"], strict=True):
        # Independent arithmetic oracle: no public evaluator used in expectation.
        expected = -3.5 if float(np.float32(point[0])) < float(np.float32(0.25)) else 6.5
        expected = 1 / (1 + math.exp(-expected)) if objective == "binary:logistic" else expected
        assert output == pytest.approx([expected], rel=1e-6)
    expected_right = 1 / (1 + math.exp(-6.5)) if objective == "binary:logistic" else 6.5
    assert result["outputs"][result["grid"].index([0.25])] == pytest.approx(
        [expected_right], rel=1e-6
    )
    assert all("equality right" in b["routing"] for b in result["boundaries"])
    cards = inspect_tree_workbench(task, [0, 3])["trees"]
    assert len(cards) == 2
    for card in cards:
        for path in card["paths"]:
            expected_leaf = 1 if float(np.float32(task.inputs[path["row"], 0])) < 0.25 else 2
            assert path["nodes"] == [0, expected_leaf]


@pytest.mark.parametrize(
    "name", ["tabicl-fixed-tree-cpu", "tabicl-source-tree-cpu", "tabicl-population-tree-cpu"]
)
def test_actual_tabicl_archives_bind_retained_runtime_inputs(tmp_path: Path, name: str) -> None:
    session = ExplorerSession(tmp_path)
    created = session.request(
        "generate_training",
        {
            "request_json": Path(f"configs/generation/{name}.json").read_text(),
            "seed": 29,
            "task_id": 0,
        },
    )
    assert session.task is not None
    task = session.task
    inventory = inspect_tree_response(task, row=3)
    assert inventory["components"]
    component = inventory["components"][0]
    baseline = component["baseline_input"]
    low = float(baseline[0])
    high = low + max(0.1, abs(low) * 0.1)
    result = inspect_tree_response(
        task,
        row=3,
        component=component["name"],
        axes=[{"index": 0, "low": low, "high": high}],
        points=2,
    )
    trace = p.explain_generation(task, [3])
    node = int(component["name"].split("nodes[")[1].split("]")[0])
    step = next(step for step in trace["nodes"] if step["id"] == f"function-{node}")
    assert result["outputs"][0] == step["values"][0]
    session.request("open", {"archive": created["archive"], "task_id": 0})
    assert session.task.recipe_json == task.recipe_json
    assert (
        inspect_tree_response(
            session.task,
            row=3,
            component=component["name"],
            axes=[{"index": 0, "low": low, "high": high}],
            points=2,
        )
        == result
    )
