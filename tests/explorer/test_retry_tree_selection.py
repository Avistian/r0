"""Original row ownership survives retry repair and bounded diagram selection."""

import json
from pathlib import Path

import numpy as np
import pytest

from r0.modules import priors as p
from r0.modules.explorer import ExplorerSession
from r0.modules.explorer.lib.tree_response_view import inspect_tree_response
from r0.modules.explorer.lib.tree_workbench import inspect_tree_workbench
from r0.modules.priors.lib.tabicl_addressed_source_output import generate_source_inner
from r0.modules.priors.lib.tabicl_retry_addressing import retry_mechanism_address


@pytest.mark.parametrize("rows", [80, 300])
def test_large_row_owned_forest_selects_original_owner_not_slice_position(rows: int) -> None:
    recipe = p.DirectForestRecipe(
        plan=p.RecursiveForestPlan(
            input_width=1,
            intervals=((-3.0, 3.0),),
            estimators=1,
            min_depth=1,
            max_depth=1,
            lifecycle="fresh-forest-per-row",
            populations=rows,
        ),
        rows=rows,
        context_rows=rows // 2,
    )
    task = p.generate_task(recipe, seed=28, task_id=5)
    selected = [rows - 1, 0, rows - 1]
    result = inspect_tree_workbench(task, selected)
    assert result["diagram_selection"]["total_retained_trees"] == rows
    assert result["diagram_selection"]["shown_trees"] == 2
    assert result["diagram_selection"]["truncated"]
    raw = json.loads(task.recipe_json)["recipe"]["forest"]["forests"]
    for card, owner in zip(result["trees"], [rows - 1, 0], strict=True):
        assert card["semantics"]["original_population"] == owner
        expected = raw[owner]["trees"][0]["nodes"]
        assert [list(node["value"]) for node in card["nodes"]] == [
            node["value"] for node in expected
        ]
        node = expected[0]
        leaf = node["left"] if float(task.inputs[owner, 0]) <= node["threshold"] else node["right"]
        assert all(path["nodes"] == [0, leaf] and path["row"] == owner for path in card["paths"])
        assert card["nodes"][0]["occupancy"] == (1 if rows <= 256 else None)
    root = raw[-1]["trees"][0]["nodes"][0]
    threshold = root["threshold"]
    response = inspect_tree_response(
        task,
        row=rows - 1,
        component="direct forest",
        axes=[{"index": 0, "low": threshold - 0.1, "high": threshold + 0.1}],
        points=2,
    )
    assert response["components"][0]["semantics"]["row_population"] == rows - 1
    nodes = raw[-1]["trees"][0]["nodes"]
    for point, output in zip(response["grid"], response["outputs"], strict=True):
        leaf = root["left"] if point[0] <= threshold else root["right"]
        assert np.asarray(output).ravel().tolist() == nodes[leaf]["value"]


def test_actual_retry_archive_binds_permuted_raw_rows_and_preserves_admission(
    tmp_path: Path,
) -> None:
    session = ExplorerSession(tmp_path)
    document = Path("configs/generation/tabicl-retried-tree-cpu.json").read_text()
    limits = p.CausalLimits(**json.loads(document)["causal_limits"])
    created = session.request(
        "generate_training", {"request_json": document, "seed": 33, "task_id": 4}
    )
    assert session.task is not None
    task = session.task
    with pytest.raises(ValueError, match="limits"):
        inspect_tree_workbench(task, [0])
    selected = [len(task.inputs) - 1, 0]
    cards = inspect_tree_workbench(task, selected, limits=limits)
    raw = json.loads(task.recipe_json)["recipe"]
    attempt = raw["attempts"][-1]
    expected_rows = [attempt["postprocess"]["row_permutation"][row] for row in selected]
    assert cards["source_row_mapping"]["raw_rows"] == expected_rows
    retained = p.recipe_from_dict(raw, limits=limits)
    from r0.modules.priors.lib.tabicl_retry_records import TabICLRetriedSource

    assert isinstance(retained, TabICLRetriedSource)
    address = retry_mechanism_address(retained.address, len(retained.attempts) - 1)
    source = generate_source_inner(
        retained.attempts[-1].inner, seed=address.episode_seed, task_id=retained.task_id
    )
    original_trace = p.explain_generation(source, expected_rows, limits=limits)
    original_steps = {step["id"]: step for step in original_trace["nodes"]}
    inventory = inspect_tree_response(task, row=selected[0], limits=limits)
    assert inventory["components"]
    component = inventory["components"][0]
    trace = p.explain_generation(task, selected, limits=limits)
    node = int(component["name"].split("nodes[")[1].split("]")[0])
    steps = {step["id"]: step for step in trace["nodes"]}
    baseline = component["baseline_input"]
    response = inspect_tree_response(
        task,
        row=selected[0],
        component=component["name"],
        axes=[{"index": 0, "low": baseline[0], "high": baseline[0] + 0.1}],
        points=2,
        limits=limits,
    )
    assert response["outputs"][0] == steps[f"raw-function-{node}"]["values"][0]
    assert response["outputs"][0] == original_steps[f"function-{node}"]["values"][0]
    assert component["semantics"]["source_row_mapping"]["raw_rows"] == expected_rows[:1]
    session.request("open", {"archive": created["archive"], "task_id": 4})
    assert session.task.episode_id == task.episode_id
    assert inspect_tree_workbench(session.task, selected, limits=limits) == cards


def test_actual_tabforest_uses_retained_fit_and_explicit_node_cap(tmp_path: Path) -> None:
    session = ExplorerSession(tmp_path)
    session.request(
        "generate_training",
        {
            "request_json": Path("configs/generation/tabforest-batch-cpu.json").read_text(),
            "seed": 28,
            "task_id": 0,
        },
    )
    assert session.task is not None
    task = session.task
    with pytest.raises(ValueError, match="selected nodes; caller node limit"):
        inspect_tree_workbench(task, [255])
    limits = p.CausalLimits(nodes=4096)
    cards = inspect_tree_workbench(task, [255], limits=limits)
    assert cards["diagram_selection"]["total_retained_trees"] == 1
    assert len(cards["trees"][0]["nodes"]) > 1024
    result = inspect_tree_response(task, row=255, limits=limits)
    assert result["components"][0]["baseline_input"] == [float(value) for value in task.inputs[255]]
    baseline = float(task.inputs[255, 0])
    response = inspect_tree_response(
        task,
        row=255,
        component="recipe.fit.function",
        axes=[{"index": 0, "low": baseline, "high": baseline + 0.00001}],
        points=2,
        limits=limits,
    )
    assert response["outputs"][0] == [float(value) for value in task.scores[255]]


def test_retry_repaired_nonidentity_rows_use_original_retained_component() -> None:
    from r0.modules.priors.lib.tabicl_addressing import TabICLAddressing
    from r0.modules.priors.lib.tabicl_retry_request import TabICLRetryRequest
    from r0.modules.priors.lib.tabicl_retry_sampling import sample_tabicl_retried_source
    from r0.modules.priors.lib.tabicl_shape_options import TabICLShapeOptions
    from r0.modules.priors.lib.tabicl_source_request import TabICLSourceRequest

    cap = p.CausalLimits(working_bytes=1024**3)
    request = TabICLRetryRequest(
        TabICLSourceRequest(
            TabICLAddressing(0, 7, 3, 2),
            TabICLShapeOptions(
                min_features=2,
                max_features=4,
                min_seq_len=None,
                max_seq_len=16,
                min_train_size=2,
                max_train_size=3,
            ),
            max_classes=2,
            mechanism_policy="tree",
            limits=cap,
        ),
        max_attempts=1,
    )
    recipe = sample_tabicl_retried_source(request, task_id=5, episode_seed=33)
    task = p.generate_task(recipe, seed=33, task_id=5)
    permutation = recipe.attempts[-1].postprocess.row_permutation
    row = next(i for i, original in enumerate(permutation) if original != i)
    original_row = permutation[row]
    result = inspect_tree_response(task, row=row, limits=cap)
    component = result["components"][0]
    assert component["semantics"]["source_row_mapping"]["raw_rows"] == [original_row]
    address = retry_mechanism_address(recipe.address, 0)
    source = generate_source_inner(recipe.attempts[-1].inner, seed=address.episode_seed, task_id=5)
    original = p.explain_generation(source, [original_row], limits=cap)
    node = int(component["name"].split("nodes[")[1].split("]")[0])
    expected = next(step for step in original["nodes"] if step["id"] == f"function-{node}")
    low = component["baseline_input"][0]
    response = inspect_tree_response(
        task,
        row=row,
        component=component["name"],
        axes=[{"index": 0, "low": low, "high": low + 0.00001}],
        points=2,
        limits=cap,
    )
    assert response["outputs"][0] == expected["values"][0]
