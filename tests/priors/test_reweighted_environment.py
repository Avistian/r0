"""Synthetic environment row laws remain inspectable through public generation."""

import json
import math
from dataclasses import asdict
from pathlib import Path

import pytest

from r0.modules import priors as p
from r0.modules.episodes import TaskType


def source(task_type: TaskType = "binary") -> p.FunctionalCausalRecipe:
    task = p.LinearRecipe(
        rows=16,
        context_rows=8,
        features=1,
        signal_features=1,
        active_features=1,
        task_type=task_type,
        classes=0 if task_type == "regression" else (3 if task_type == "multiclass" else 2),
    )
    root = p.FunctionalCausalNode(
        (), p.FrozenLinearFunction(((1.0,),)), root=p.JointRootBase("gaussian", 1)
    )
    child = p.FunctionalCausalNode(
        (0,),
        p.FrozenLinearFunction(
            ((1.0,), (-1.0,), (0.5,)) if task_type == "multiclass" else ((1.0,),)
        ),
    )
    return p.FunctionalCausalRecipe(
        task,
        (root, child),
        ((0, 0),),
        tuple((1, i) for i in range(3 if task_type == "multiclass" else 1)),
    )


def test_label_environment_reweights_classes_at_kl_point_one_and_replays():
    recipe = p.ReweightedEnvironmentRecipe(
        source(), p.EnvironmentWeightPlan(method="label", pool_rows=64)
    )
    generated = p.generate_task(recipe, seed=7, task_id=2)
    receipt = json.loads(generated.mechanism_json)["environment_weights"]
    weights = receipt["weights"]
    labels = receipt["strata"]
    assert sum(weights) == pytest.approx(1.0)
    assert math.fsum(w * math.log(len(weights) * w) for w in weights if w) == pytest.approx(
        0.1, abs=1e-8
    )
    assert set(labels) == {0, 1}
    for label in (0, 1):
        same = [w for w, y in zip(weights, labels, strict=True) if y == label]
        assert max(same) == min(same)
    assert generated.inputs.shape == (16, 1)
    assert generated.probabilities is None  # Base posterior is not the shifted posterior.
    decoded = p.recipe_from_dict(json.loads(json.dumps(asdict(recipe))))
    assert decoded == recipe
    assert p.generate_task(decoded, seed=7, task_id=2).recipe_json == generated.recipe_json


@pytest.mark.parametrize("method", ["covariate", "conditional"])
def test_distance_environment_scores_match_pool_geometry_and_conditional_class_mass(method: str):
    from dataclasses import replace

    recipe = p.ReweightedEnvironmentRecipe(
        source(), p.EnvironmentWeightPlan(method=method, pool_rows=64)
    )
    task = p.generate_task(recipe, seed=7, task_id=2)
    card = json.loads(task.mechanism_json)
    receipt = card["environment_weights"]
    pool = p.generate_task(
        replace(recipe.source, task=replace(recipe.task, rows=64, context_rows=32)),
        seed=card["pool_seed"],
        task_id=2,
    )
    column = [float(v) for v in pool.inputs[:, 0]]
    mean = math.fsum(column) / len(column)
    scale = math.sqrt(math.fsum((x - mean) ** 2 for x in column) / len(column))
    assert receipt["means"] == pytest.approx([mean])
    assert receipt["scales"] == pytest.approx([scale])
    strata = receipt["strata"]
    for i, x in enumerate(column):
        center_index = receipt["stratum_values"].index(strata[i]) if method == "conditional" else 0
        expected = -abs((x - mean) / scale - receipt["centers"][center_index][0])
        assert receipt["scores"][i] == pytest.approx(expected)
    if method == "conditional":
        for label in set(strata):
            assert sum(
                w for w, y in zip(receipt["weights"], strata, strict=True) if y == label
            ) == pytest.approx(strata.count(label) / len(strata))
    assert receipt["actual_kl"] == pytest.approx(0.1, abs=1e-8)


def test_reweighted_environment_public_saved_online_resume(tmp_path: Path):
    import torch

    from r0.modules import generation as g

    recipe = p.ReweightedEnvironmentRecipe(
        source("regression"), p.EnvironmentWeightPlan(method="conditional", pool_rows=128)
    )
    request = g.RunRequest(recipe, seed=7, count=2, max_seconds=30, max_bytes=8_000_000)
    run = g.run_generation(request, tmp_path / "saved")
    assert run.completed == 2
    assert run.failed == 0
    with g.OnlineDatasetStream(request, workers=1) as stream:
        for path in sorted((tmp_path / "saved").rglob("data-*.zip")):
            for saved in g.load_group(path):
                item = next(stream)
                assert torch.equal(saved.inputs, item.task.inputs)
                assert torch.equal(saved.targets, item.task.targets)
                assert saved.recipe_json == item.task.recipe_json
                stream.acknowledge(item.task_id, used_for_training=False)
        state = stream.state_dict()
        assert state["trained"] == 0
    assert g.run_generation(request, tmp_path / "saved").attempted == 0


def test_unattainable_and_bounded_environment_refusals_do_not_reroll():
    from dataclasses import replace

    base = source("regression")
    constant = replace(base.nodes[1], function=p.FrozenLinearFunction(((0.0,),)))
    flat = replace(base, nodes=(base.nodes[0], constant))
    with pytest.raises(ValueError, match="unattainable"):
        p.generate_task(
            p.ReweightedEnvironmentRecipe(flat, p.EnvironmentWeightPlan()), seed=1, task_id=0
        )
    with pytest.raises(ValueError, match="bisection cap"):
        p.generate_task(
            p.ReweightedEnvironmentRecipe(
                base, p.EnvironmentWeightPlan(max_iterations=1, tolerance=1e-12)
            ),
            seed=1,
            task_id=0,
        )
    zero = p.generate_task(
        p.ReweightedEnvironmentRecipe(flat, p.EnvironmentWeightPlan(target_kl=0)), seed=1, task_id=0
    )
    receipt = json.loads(zero.mechanism_json)["environment_weights"]
    assert receipt["weights"] == [1 / 256] * 256
    assert receipt["tau"] == 0


def test_environment_inspection_exposes_selection_and_refuses_changed_weights():
    from dataclasses import replace

    recipe = p.ReweightedEnvironmentRecipe(
        source(), p.EnvironmentWeightPlan(method="conditional", pool_rows=64)
    )
    task = p.generate_task(recipe, seed=7, task_id=2)
    trace = p.explain_generation(task, (0, 3))
    assert trace["environment_kl"] == pytest.approx(0.1, abs=1e-8)
    assert trace["target_max_error"] == 0
    assert trace["rows"] == [0, 3]
    card = json.loads(task.mechanism_json)
    card["environment_weights"]["weights"][0] += 0.1
    with pytest.raises(ValueError, match="environment record"):
        p.explain_generation(replace(task, mechanism_json=json.dumps(card)), (0,))


@pytest.mark.parametrize("task_type", ["regression", "multiclass"])
@pytest.mark.parametrize("method", ["label", "covariate", "conditional"])
def test_weighted_task_types_keep_declared_targets(task_type: TaskType, method: str):
    recipe = p.ReweightedEnvironmentRecipe(
        source(task_type), p.EnvironmentWeightPlan(method=method, pool_rows=128)
    )
    task = p.generate_task(recipe, seed=7, task_id=2)
    assert task.task_type == task_type
    assert len(task.classes) == (3 if task_type == "multiclass" else 0)
    card = json.loads(task.mechanism_json)["environment_weights"]
    assert card["actual_kl"] == pytest.approx(0.1, abs=1e-8)
    if task_type == "regression":
        assert len(card["regression_edges"]) == 9


def test_environment_split_changes_partition_without_changing_selected_population():
    from dataclasses import replace

    import torch

    recipe = p.ReweightedEnvironmentRecipe(source(), p.EnvironmentWeightPlan(pool_rows=64))
    other = replace(recipe, source=replace(recipe.source, task=replace(recipe.task, split=1)))
    first = p.generate_task(recipe, seed=7, task_id=2)
    second = p.generate_task(other, seed=7, task_id=2)
    assert torch.equal(first.inputs, second.inputs)
    assert torch.equal(first.targets, second.targets)
    assert first.source_task_id == second.source_task_id
    assert first.episode_id != second.episode_id
    assert not torch.equal(first.context_indices, second.context_indices)


def test_environment_admission_reserves_retained_output_row_indices():
    from dataclasses import replace

    base = source()
    base = replace(
        base,
        task=replace(base.task, rows=4096, context_rows=2048),
        limits=replace(base.limits, parameters=1000),
    )
    with pytest.raises(ValueError, match="retained weights"):
        p.ReweightedEnvironmentRecipe(base, p.EnvironmentWeightPlan(pool_rows=16))
