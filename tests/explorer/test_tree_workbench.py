"""Saved frozen trees expose original routing and population occupancy."""

import json
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from r0.modules import generation as g
from r0.modules import priors as p
from r0.modules.explorer.lib.tree_workbench import inspect_tree_workbench


def _saved(task: p.TrainingTask, path: Path) -> p.TrainingTask:
    task_id = json.loads(task.recipe_json)["task_id"]
    g.save_group(path, [(task_id, task)], max_bytes=8 * 1024**2)
    return next(g.load_group(path))


def _graph(function: p.FrozenTreeFunction | p.FrozenFittedTreeFunction) -> p.FunctionalCausalRecipe:
    return p.FunctionalCausalRecipe(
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


def test_direct_row_owned_forests_use_original_rows_and_preserve_empty_leaves(
    tmp_path: Path,
) -> None:
    recipe = p.DirectForestRecipe(
        plan=p.RecursiveForestPlan(
            input_width=1,
            intervals=((-3.0, 3.0),),
            estimators=2,
            min_depth=1,
            max_depth=1,
            lifecycle="fresh-forest-per-row",
            populations=16,
        ),
        rows=16,
        context_rows=8,
    )
    task = _saved(p.generate_task(recipe, seed=28, task_id=5), tmp_path / "direct.zip")
    result = inspect_tree_workbench(task, [15, 0, 15])
    assert len(result["trees"]) == 32
    assert result["episode_id"] == task.episode_id
    for tree in result["trees"]:
        assert tree["population_rows"] == 1
        leaves = [node for node in tree["nodes"] if node["left"] == -1]
        assert sorted(node["occupancy"] for node in leaves) == [0, 1]
    last = result["trees"][-1]
    assert [path["row"] for path in last["paths"]] == [15, 15]
    decoded = p.recipe_from_dict(json.loads(task.recipe_json)["recipe"])
    assert isinstance(decoded, p.RealizedDirectForestRecipe)
    oracle = p.inspect_recursive_forest(decoded.forest, task.inputs.numpy())
    assert last["paths"][0]["nodes"] == list(oracle[15][1])
    task.inputs[7, 0] += 0.1
    with pytest.raises(ValueError, match="complete frozen replay"):
        inspect_tree_workbench(task, [15])


def test_oblivious_equality_routes_left_and_counts_full_population(tmp_path: Path) -> None:
    provisional = p.FrozenTreeFunction(1, ((0,),), ((0.0,),), (((-1.0,), (1.0,)),))
    baseline = p.generate_task(_graph(provisional), seed=31, task_id=0)
    threshold = float(baseline.inputs[0, 0])
    function = p.FrozenTreeFunction(1, ((0,),), ((threshold,),), (((-1.0,), (1.0,)),))
    task = _saved(p.generate_task(_graph(function), seed=31, task_id=0), tmp_path / "tree.zip")
    result = inspect_tree_workbench(task, [0, 15])
    tree = result["trees"][0]
    assert tree["paths"][0]["nodes"] == [0, 1]
    assert tree["nodes"][1]["leaf_code"] == 0
    assert tree["population_rows"] == 16
    assert tree["nodes"][1]["occupancy"] == int((task.inputs[:, 0] <= threshold).sum())
    assert sum(node["occupancy"] for node in tree["nodes"] if node["left"] == -1) == 16


def test_fitted_split_tables_keep_float32_routing_and_reduction(tmp_path: Path) -> None:
    table = p.FittedSplitTable(
        (0, -2, -2), (0.0, 0.0, 0.0), (1, -1, -1), (2, -1, -1), ((0.0,), (-2.0,), (3.0,))
    )
    function = p.FrozenFittedTreeFunction(1, (p.FittedTreeOutput((table,), "mean"),))
    task = _saved(p.generate_task(_graph(function), seed=32, task_id=1), tmp_path / "fitted.zip")
    tree = inspect_tree_workbench(task, [0, 3])["trees"][0]
    assert tree["semantics"]["reduction"] == "mean"
    assert "float32" in tree["nodes"][0]["comparison"]
    assert tree["nodes"][1]["occupancy"] == int((task.inputs[:, 0].to(torch.float32) <= 0.0).sum())
    assert tree["semantics"]["selected_output_scores"] == [
        [float(task.scores[i, 0])] for i in [0, 3]
    ]
    with pytest.raises(ValueError, match="row indices"):
        inspect_tree_workbench(task, [16])


def test_large_population_keeps_selected_paths_without_claiming_full_occupancy(
    tmp_path: Path,
) -> None:
    function = p.FrozenTreeFunction(1, ((0,),), ((0.0,),), (((-1.0,), (1.0,)),))
    base = _graph(function)
    recipe = replace(base, task=replace(base.task, rows=300, context_rows=200))
    task = _saved(p.generate_task(recipe, seed=31, task_id=0), tmp_path / "large.zip")
    tree = inspect_tree_workbench(task, [299, 0])["trees"][0]
    assert [path["row"] for path in tree["paths"]] == [299, 0]
    assert all(node["occupancy"] is None for node in tree["nodes"])
    assert "256-row bound" in tree["occupancy_scope"]
    assert tree["population_rows"] is None


def test_fitted_probability_average_and_majority_keep_distinct_class_scores(tmp_path: Path) -> None:
    tables = tuple(
        p.FittedSplitTable((-2,), (0.0,), (-1,), (-1,), (values,))
        for values in ((0.51, 0.49), (0.51, 0.49), (0.01, 0.99))
    )
    expected = {"probability_mean": (1.03 / 3, 1.97 / 3), "majority": (2 / 3, 1 / 3)}
    for rule, probabilities in expected.items():
        function = p.FrozenFittedTreeFunction(
            1, (p.FittedTreeOutput(tables, rule, classes=(0, 1)),)
        )
        task = _saved(
            p.generate_task(_graph(function), seed=32, task_id=1), tmp_path / f"{rule}.zip"
        )
        trees = inspect_tree_workbench(task, [0])["trees"]
        assert len(trees) == 3
        assert trees[0]["semantics"]["reduction"] == rule
        assert trees[0]["semantics"]["classes"] == [0, 1]
        assert trees[0]["semantics"]["selected_output_scores"][0] == pytest.approx(probabilities)
        assert trees[2]["nodes"][0]["value"] == [0.01, 0.99]


@pytest.mark.parametrize("family", ["soft", "soft-pruned"])
@pytest.mark.parametrize("ensemble", [False, True])
def test_retained_soft_source_tracks_mass_and_rejects_receipt_corruption(
    tmp_path: Path, family: str, ensemble: bool
) -> None:
    from dataclasses import asdict

    from r0.modules.generation.lib.tree_extension_construction import generate_tree_extension

    request = p.TreeExtensionRequest(
        p.LinearRecipe(rows=16, context_rows=8, features=2, signal_features=2, active_features=2),
        families=(family,),
        min_depth=2,
        max_depth=2,
    )
    controls = (
        {
            "topology": "tree-ensemble",
            "members": [asdict(request), asdict(request)],
            "weights": [0.3, 0.7],
            "reduction": "mean",
        }
        if ensemble
        else {"topology": "tree-extension", "request": asdict(request)}
    )
    construction = g.GraphConstruction(json.dumps(controls), 42)
    task = _saved(
        generate_tree_extension(
            construction, limits=p.CausalLimits(), seed=29, task_id=0, device="cpu"
        ),
        tmp_path / "soft.zip",
    )
    result = inspect_tree_workbench(task, [15, 0, 15])
    tree = result["trees"][0]
    assert tree["semantics"]["kind"] == "soft"
    assert tree["paths"] == []
    assert [flow["row"] for flow in tree["flows"]] == [15, 0, 15]
    leaves = [node for node in tree["nodes"] if node["left"] == -1]
    assert sum(node["occupancy"] for node in leaves) == pytest.approx(16.0)
    for flow in tree["flows"]:
        assert sum(flow["masses"][node["id"]] for node in leaves) == pytest.approx(1.0)
        for node in tree["nodes"]:
            if node["left"] != -1:
                probability = float(
                    torch.sigmoid(
                        (
                            task.inputs[flow["row"]].double()
                            @ torch.tensor(node["weights"], dtype=torch.float64)
                            - node["threshold"]
                        )
                        / node["temperature"]
                    )
                )
                assert flow["right_probabilities"][str(node["id"])] == pytest.approx(probability)
                assert flow["masses"][node["right"]] == pytest.approx(
                    flow["masses"][node["id"]] * probability
                )
    record = json.loads(task.recipe_json)
    receipt = (
        record["construction"]["members"][0] if ensemble else record["construction"]["sampled"]
    )
    receipt["final"] = receipt["initial"]
    with pytest.raises(ValueError, match="replay"):
        inspect_tree_workbench(replace(task, recipe_json=json.dumps(record)), [0])


@pytest.mark.parametrize(
    "name",
    [
        "probability-forest-cpu",
        "forest-resampling-cpu",
        "sampled-tree-ensemble-cpu",
        "soft-oblique-tree-cpu",
    ],
)
def test_saved_repository_tree_presets_have_truthful_topology(tmp_path: Path, name: str) -> None:
    from r0.modules.explorer import ExplorerSession

    session = ExplorerSession(tmp_path)
    session.request(
        "generate_training",
        {
            "request_json": Path(f"configs/generation/{name}.json").read_text(),
            "seed": 29,
            "task_id": 0,
        },
    )
    assert session.task is not None
    result = inspect_tree_workbench(session.task, [0, 3])
    if name == "soft-oblique-tree-cpu":
        assert result["trees"] == []
        assert "not" in result["notice"] or "no uniquely" in result["notice"]
    else:
        assert result["trees"]
        assert all(".fits[" not in tree["name"] for tree in result["trees"])
        assert all(tree["population_rows"] is not None for tree in result["trees"])


@pytest.mark.parametrize(
    "name",
    [
        "observed-tree-ensemble-cpu",
        "measured-tree-ensemble-cpu",
        "quantile-tree-ensemble-cpu",
        "typed-tree-ensemble-cpu",
    ],
)
def test_observed_tree_presets_restore_original_clean_source_rows(
    tmp_path: Path, name: str
) -> None:
    from r0.modules.explorer import ExplorerSession

    session = ExplorerSession(tmp_path)
    session.request(
        "generate_training",
        {
            "request_json": Path(f"configs/generation/{name}.json").read_text(),
            "seed": 29,
            "task_id": 0,
        },
    )
    assert session.task is not None
    task = session.task
    source = p.restore_observation_source(task)
    selected = [len(task.inputs) - 1, 0, len(task.inputs) - 1]
    actual = inspect_tree_workbench(task, selected)
    expected = inspect_tree_workbench(source, selected)
    assert actual["episode_id"] == task.episode_id
    assert actual["clean_source"]["episode_id"] == source.episode_id
    assert actual["original_rows"] == selected
    assert actual["trees"]
    for tree, clean in zip(actual["trees"], expected["trees"], strict=True):
        assert tree["paths"] == clean["paths"]
        assert tree.get("flows") == clean.get("flows")
        assert tree["nodes"] == clean["nodes"]
        assert "privileged clean source" in tree["occupancy_scope"]
    assert "not masked" in actual["notice"]
