"""Exact response diagnostics use original bindings and retained split semantics."""

import json
from pathlib import Path

import numpy as np
import pytest

from r0.modules import generation as g
from r0.modules import priors as p
from r0.modules.explorer.lib.tree_response_view import inspect_tree_response


def _task(function: p.FrozenTreeFunction | p.FrozenFittedTreeFunction) -> p.TrainingTask:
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
    return p.generate_task(recipe, seed=31, task_id=0)


def test_oblivious_exact_boundary_and_saved_replay(tmp_path: Path) -> None:
    task = _task(p.FrozenTreeFunction(1, ((0,),), ((0.0,),), (((-2.0,), (3.0,)),)))
    g.save_group(tmp_path / "task.zip", [(0, task)], max_bytes=8 * 1024**2)
    task = next(g.load_group(tmp_path / "task.zip"))
    result = inspect_tree_response(
        task,
        row=7,
        component="recipe.nodes[1].function",
        axes=[{"index": 0, "low": -1.0, "high": 1.0}],
        points=3,
    )
    for point, output in zip(result["grid"], result["outputs"], strict=True):
        assert output == ([-2.0] if point[0] <= 0 else [3.0])
    assert result["baseline_input"] == np.asarray(task.inputs[7].numpy()).tolist()
    assert any(point[0] == np.nextafter(0.0, 1.0) for point in result["grid"])
    assert result["boundaries"]
    endpoint = inspect_tree_response(
        task,
        row=7,
        component="recipe.nodes[1].function",
        axes=[{"index": 0, "low": 0.0, "high": 1.0}],
        points=3,
    )
    boundary = endpoint["boundaries"][0]
    assert boundary["outside_range_probes"] == [float(np.nextafter(0.0, -1.0))]
    assert all([value] in endpoint["grid"] for value in boundary["probes"])
    assert all([value] not in endpoint["grid"] for value in boundary["outside_range_probes"])
    task.inputs[3, 0] += 1
    with pytest.raises(ValueError, match="replay"):
        inspect_tree_response(task, row=7)


def test_fitted_float32_routing_and_probabilities() -> None:
    table = p.FittedSplitTable(
        (0, -2, -2), (0.0, 0.0, 0.0), (1, -1, -1), (2, -1, -1), ((0.5, 0.5), (0.8, 0.2), (0.1, 0.9))
    )
    task = _task(
        p.FrozenFittedTreeFunction(
            1, (p.FittedTreeOutput((table,), "probability_mean", classes=(0, 1)),)
        )
    )
    result = inspect_tree_response(
        task,
        row=0,
        component="recipe.nodes[1].function",
        axes=[{"index": 0, "low": -1.0, "high": 1.0}],
        points=3,
    )
    assert result["fitted_output_scores"] is not None
    assert any("float32" in item["routing"] for item in result["boundaries"])


def test_row_owned_direct_uses_original_forest() -> None:
    task = p.generate_task(
        p.DirectForestRecipe(
            plan=p.RecursiveForestPlan(
                input_width=1,
                intervals=((-3.0, 3.0),),
                estimators=1,
                min_depth=1,
                max_depth=1,
                lifecycle="fresh-forest-per-row",
                populations=16,
            ),
            rows=16,
            context_rows=8,
        ),
        seed=28,
        task_id=5,
    )
    result = inspect_tree_response(
        task,
        row=15,
        component="direct forest",
        axes=[{"index": 0, "low": -3.0, "high": 3.0}],
        points=3,
    )
    recipe = p.recipe_from_dict(json.loads(task.recipe_json)["recipe"])
    assert isinstance(recipe, p.RealizedDirectForestRecipe)
    forest = recipe.forest.forests[15]
    from r0.modules.priors.lib.recursive_forest_evaluation import evaluate_recursive_forest

    assert (
        result["outputs"] == evaluate_recursive_forest(forest, np.asarray(result["grid"])).tolist()
    )
    assert result["semantics"]["row_population"] == 15


def test_probability_forest_retained_probabilities_no_emission_resampling(tmp_path: Path) -> None:
    from r0.modules.explorer import ExplorerSession

    session = ExplorerSession(tmp_path)
    session.request(
        "generate_training",
        {
            "request_json": Path("configs/generation/probability-forest-cpu.json").read_text(),
            "seed": 29,
            "task_id": 0,
        },
    )
    assert session.task is not None
    task = session.task
    result = inspect_tree_response(
        task,
        row=0,
        component="probability forest",
        axes=[{"index": 0, "low": -1.0, "high": 1.0}],
        points=2,
    )
    assert result["kind"] == "probabilities"
    assert result["semantics"]["emission"] == "not resampled"
    assert np.allclose(np.asarray(result["outputs"]).sum(axis=1), 1)


def test_soft_receipt_two_axes_matches_original_component_and_bounds() -> None:
    from dataclasses import asdict

    from r0.modules.generation.lib.tree_extension_construction import generate_tree_extension

    request = p.TreeExtensionRequest(
        p.LinearRecipe(rows=16, context_rows=8, features=2, signal_features=2, active_features=2),
        families=("soft",),
        min_depth=1,
        max_depth=1,
    )
    task = generate_tree_extension(
        g.GraphConstruction(
            json.dumps({"topology": "tree-extension", "request": asdict(request)}), 42
        ),
        limits=p.CausalLimits(),
        seed=29,
        task_id=0,
        device="cpu",
    )
    inventory = inspect_tree_response(task, row=3)
    name = inventory["components"][0]["name"]
    axes = [
        {"index": i, "low": float(task.inputs[3, i]), "high": float(task.inputs[3, i]) + 0.1}
        for i in range(2)
    ]
    result = inspect_tree_response(task, row=3, component=name, axes=axes, points=2)
    assert result["outputs"][0][0] == pytest.approx(float(task.scores[3]))
    assert result["semantics"]["kind"] == "soft"
    with pytest.raises(ValueError, match="unique"):
        inspect_tree_response(task, row=3, component=name, axes=[axes[0], axes[0]])
    with pytest.raises(ValueError, match="2..17"):
        inspect_tree_response(task, row=3, component=name, axes=axes, points=10000)


def test_two_axis_grid_rejects_boundary_overflow_instead_of_dropping_probes() -> None:
    task = p.generate_task(
        p.DirectForestRecipe(
            plan=p.RecursiveForestPlan(
                input_width=2, intervals=((-3.0, 3.0),) * 2, estimators=1, min_depth=1, max_depth=1
            ),
            rows=16,
            context_rows=8,
        ),
        seed=28,
        task_id=5,
    )
    with pytest.raises(ValueError, match="every boundary probe"):
        inspect_tree_response(
            task,
            row=0,
            component="direct forest",
            axes=[{"index": i, "low": -3.0, "high": 3.0} for i in range(2)],
            points=17,
        )


def test_public_session_response_read_only_and_stale_guard(tmp_path: Path) -> None:
    from r0.modules.explorer import ExplorerSession

    task = _task(p.FrozenTreeFunction(1, ((0,),), ((0.0,),), (((-2.0,), (3.0,)),)))
    session = ExplorerSession(tmp_path)
    created = session.request("generate", {"record_json": task.recipe_json})
    active = session.task
    controls = {
        "row": 7,
        "component": "recipe.nodes[1].function",
        "axes": [{"index": 0, "low": -1.0, "high": 1.0}],
        "expected_episode_id": created["view"]["episode_id"],
    }
    result = session.request("tree_response", controls)["tree_response"]
    assert result["episode_id"] == task.episode_id
    assert session.task is active
    assert session.task is not None
    assert session.task.recipe_json == task.recipe_json
    with pytest.raises(ValueError, match="active dataset changed"):
        session.request("tree_response", {**controls, "expected_episode_id": "stale"})
    with pytest.raises(ValueError, match="CausalLimits"):
        inspect_tree_response(task, row=0, limits=False)  # type: ignore[arg-type]
