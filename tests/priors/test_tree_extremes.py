"""Hand-derived tree extreme cards through traversal, generated tasks and saved archives."""

import json
import math
from dataclasses import replace
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from r0.modules import priors as p
from r0.modules.generation import load_group, save_group

CARDS = sorted((Path(__file__).parents[1] / "fixtures" / "tree_extremes").glob("*.json"))


def card(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def as_paths(paths: list[list[list[int]]]) -> tuple[tuple[tuple[int, ...], ...], ...]:
    return tuple(tuple(tuple(path) for path in row) for row in paths)


def native(forest: p.RecursiveForest) -> p.NativeCausalRecipe:
    width, classes = forest.input_width, forest.classes
    controls = p.LinearRecipe(
        rows=16,
        context_rows=8,
        features=width,
        signal_features=width,
        active_features=width,
        task_type="regression" if classes == 0 else "binary" if classes == 2 else "multiclass",
        classes=classes,
    )
    identity = tuple(tuple(float(i == j) for j in range(width)) for i in range(width))
    root = p.NativeCausalNode(
        p.FunctionalCausalNode(
            (), p.FrozenLinearFunction(identity), p.JointRootBase("gaussian", width)
        )
    )
    node = p.recursive_forest_native_node(
        p.FrozenRecursiveForestFunction(forest),
        parents=(0,),
        vocabulary=tuple(f"class-{k}" for k in range(classes)),
    )
    return p.NativeCausalRecipe(controls, (root, node), tuple((0, j) for j in range(width)), (1, 0))


def outputs(forest: p.RecursiveForest, x: np.ndarray) -> np.ndarray:
    result = p.evaluate_recursive_forest(forest, x)
    return result[:, 0] if forest.task == "regression" else result


@pytest.mark.parametrize("path", CARDS, ids=[c.stem for c in CARDS])
def test_paths_and_outputs_match_hand_derivation(path: Path):
    data = card(path)
    forest = p.recursive_forest_from_dict(data["forest"])
    x = np.array(data["probes"], dtype=np.float64)
    assert p.inspect_recursive_forest(forest, x) == as_paths(data["expected_paths"])
    expected = data.get("expected_labels", {forest.tie_break: data.get("expected_outputs")})
    for policy, values in expected.items():
        variant = replace(forest, tie_break=policy)
        result = p.evaluate_recursive_forest(variant, x)
        np.testing.assert_array_equal(result, np.array(values, dtype=result.dtype))
        np.testing.assert_array_equal(p.evaluate_recursive_forest(variant, x[::-1]), result[::-1])
        for i in range(len(x)):
            np.testing.assert_array_equal(
                p.evaluate_recursive_forest(variant, x[i : i + 1]), result[i : i + 1]
            )
        frozen = p.evaluate_frozen_function(
            p.FrozenRecursiveForestFunction(variant), torch.tensor(x, dtype=torch.float64)
        ).numpy()
        if forest.task == "regression":
            np.testing.assert_array_equal(frozen, result)
        else:
            np.testing.assert_array_equal(frozen, np.eye(forest.classes)[result])


@pytest.mark.parametrize("path", CARDS, ids=[c.stem for c in CARDS])
def test_task_leaf_occupancy_and_archive_replay(path: Path, tmp_path: Path):
    data = card(path)
    forest = p.recursive_forest_from_dict(data["forest"])
    recipe = native(forest)
    task = p.generate_task(recipe, seed=7, task_id=29)
    x = task.inputs.numpy()
    np.testing.assert_array_equal(task.targets.numpy(), outputs(forest, x))
    if "task_class_counts" in data:
        assert len(task.classes) == forest.classes
        counts = np.bincount(task.targets.numpy(), minlength=forest.classes)
        assert counts.tolist() == data["task_class_counts"]
    paths = p.inspect_recursive_forest(forest, x)
    for t, tree in enumerate(forest.trees):
        reached = sorted({row[t][-1] for row in paths})
        assert reached == data["task_occupied_leaves"][t]
        assert all(tree.nodes[leaf].left == -1 for leaf in reached)
        if data["empty_leaves"] and data["empty_leaves"][t]:
            assert not set(reached) & set(data["empty_leaves"][t])
    archive = tmp_path / f"{data['case']}.zip"
    save_group(archive, [(29, task)], max_bytes=4 * 1024**2)
    loaded = next(load_group(archive))
    assert loaded.episode() == task.episode()
    reopened = p.recipe_from_dict(json.loads(loaded.recipe_json)["recipe"])
    assert reopened == recipe
    replay = p.generate_task(reopened, seed=7, task_id=29)
    assert torch.equal(replay.inputs, task.inputs)
    assert torch.equal(replay.targets, task.targets)


def test_regression_answers_equal_exact_sum_of_rounded_quotients():
    for path in CARDS:
        data = card(path)
        forest = p.recursive_forest_from_dict(data["forest"])
        if forest.task != "regression":
            continue
        x = np.array(data["probes"], dtype=np.float64)
        for row, expected in zip(
            p.inspect_recursive_forest(forest, x), data["expected_outputs"], strict=True
        ):
            leaves = [
                t.nodes[route[-1]].value[0] for t, route in zip(forest.trees, row, strict=True)
            ]
            assert float(sum(Fraction(v / len(leaves)) for v in leaves)) == expected[0]


def test_repeated_split_leaf_is_unreachable_on_boundary_grid():
    forest = p.recursive_forest_from_dict(
        card(CARDS[0].with_name("empty-leaf-depth-two.json"))["forest"]
    )
    edges = [0.25, math.nextafter(0.25, -math.inf), math.nextafter(0.25, math.inf)]
    axis = sorted({*edges, 0.5, -1e300, 1e300, *np.linspace(-2.0, 2.0, 41).tolist()})
    x = np.array([(a, b) for a in axis for b in axis], dtype=np.float64)
    assert all(row[0][-1] != 5 for row in p.inspect_recursive_forest(forest, x))
    assert 99.0 not in p.evaluate_recursive_forest(forest, x)
