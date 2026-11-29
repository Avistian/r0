"""Retained table identity, raw root custody and compiled MLP archive replay."""

import copy
import json
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pytest
import torch

from r0.modules import generation as g
from r0.modules import priors as p
from r0.modules.episodes import TaskType


def build(method: str = "mixed", engine: str = "PCG64", task_type: TaskType = "regression"):
    outputs = 3 if task_type == "multiclass" else 1
    task = p.LinearRecipe(
        rows=16,
        context_rows=8,
        features=2,
        signal_features=2,
        active_features=2,
        task_type=task_type,
        classes=0 if task_type == "regression" else 3 if task_type == "multiclass" else 2,
    )
    function = p.FrozenNetworkFunction(
        2,
        (
            p.NetworkBlock(
                (0,), (p.NetworkAffine(((1.0, 2.0), (0.5, -1.0)), (0.1, 0.2), placement="before"),)
            ),
            p.NetworkBlock(
                (1,),
                (
                    p.NetworkAffine(
                        tuple((2.0 + i, -1.0) for i in range(outputs)),
                        (0.3,) * outputs,
                        placement="before",
                    ),
                ),
            ),
        ),
    )
    source = p.NetworkRecipe(task, function)
    roots = p.sample_source_root_profile(
        p.SourceRootProfile(2, selector=f"tabicl-code-{method}", presample_gaussian=True),
        model_rng=np.random.default_rng(11),
        selection_rng=np.random.default_rng(3),
    )
    plan = p.NetworkInnovationPlan(
        (None, p.NetworkInnovationStage((0.0,) * outputs, (0.2,) * outputs)),
        profile="tabicl-9530bd6-placement",
    )
    return p.sample_tabicl_population_network(
        source,
        plan,
        roots,
        seed=33,
        task_id=2**54 + 1,
        population_rng=np.random.Generator(getattr(np.random, engine)(71)),
        activation_rng=np.random.Generator(getattr(np.random, engine)(8)),
        choice=p.sample_tabicl_activation_choice(np.random.default_rng(19)),
    )


@pytest.mark.parametrize("method", ["normal", "uniform", "mixed"])
@pytest.mark.parametrize("engine", ["PCG64", "Philox"])
def test_actual_population_roundtrip_and_emission(method: str, engine: str, tmp_path: Path):
    recipe = build(method, engine)
    restored = p.recipe_from_dict(json.loads(json.dumps(asdict(recipe))))
    assert restored == recipe
    task = p.generate_task(restored, seed=recipe.seed, task_id=recipe.task_id)
    torch.testing.assert_close(task.inputs, torch.tensor(recipe.values, dtype=torch.float64))
    again = p.generate_task(recipe, seed=recipe.seed, task_id=recipe.task_id)
    assert task.recipe_json == again.recipe_json
    assert torch.equal(task.targets, again.targets)
    path = tmp_path / "table.zip"
    g.save_group(path, [(recipe.task_id, task)], max_bytes=32 * 1024**2)
    saved = next(g.load_group(path))
    assert saved.recipe_json == task.recipe_json
    assert torch.equal(saved.inputs, task.inputs)
    trace = p.explain_generation(saved, [15, 0, 15])
    assert trace["signal_max_error"] < 1e-12
    assert trace["target_max_error"] < 1e-12
    with pytest.raises(ValueError, match="tensors"):
        p.explain_generation(replace(saved, inputs=saved.inputs + 0.1), [0])
    with pytest.raises(ValueError, match="identity"):
        p.generate_task(recipe, seed=recipe.seed, task_id=recipe.task_id + 1)


def test_root_rows_and_compiled_pipeline_tampering_rejected():
    recipe = build()
    values = ((recipe.values[0][0] + 0.1, recipe.values[0][1]), *recipe.values[1:])
    with pytest.raises(ValueError, match="replay"):
        replace(recipe, values=values)
    pipeline = recipe.base.nodes[2].pipeline
    assert pipeline is not None
    changed = replace(pipeline, node_importance=2.0)
    base = replace(
        recipe.base,
        nodes=(
            *recipe.base.nodes[:2],
            replace(recipe.base.nodes[2], pipeline=changed),
            *recipe.base.nodes[3:],
        ),
    )
    with pytest.raises(ValueError, match="replay"):
        replace(recipe, base=base)
    raw = asdict(recipe)
    raw["initial_rng"][0]["digest"] = "0" * 64
    with pytest.raises(ValueError, match="digest|canonical"):
        p.recipe_from_dict(raw)


def test_late_failure_rolls_back_both_streams(monkeypatch: pytest.MonkeyPatch):
    from r0.modules.priors.lib import tabicl_population_network

    recipe = build()

    def fail(*args: object, **kwargs: object):
        raise ValueError("injected compiler failure")

    monkeypatch.setattr(tabicl_population_network, "compile_tabicl_calibrated_network", fail)
    population, activation = np.random.default_rng(11), np.random.default_rng(12)
    before = copy.deepcopy((population.bit_generator.state, activation.bit_generator.state))
    with pytest.raises(ValueError, match="injected"):
        p.sample_tabicl_population_network(
            recipe.source,
            recipe.plan,
            recipe.roots,
            seed=33,
            task_id=1,
            population_rng=population,
            activation_rng=activation,
        )
    assert before == (population.bit_generator.state, activation.bit_generator.state)


@pytest.mark.parametrize("task_type", ["binary", "multiclass"])
def test_classification_readouts_and_inspection(task_type: TaskType):
    recipe = build(task_type=task_type)
    task = p.generate_task(recipe, seed=recipe.seed, task_id=recipe.task_id)
    assert task.task_type == task_type
    assert task.probabilities is not None
    trace = p.explain_generation(task, [15, 0, 15])
    assert trace["target_max_error"] < 1e-12


def test_aggregate_admission_precedes_population_draw(monkeypatch: pytest.MonkeyPatch):
    from r0.modules.priors.lib import tabicl_population_network

    recipe = build()
    source = replace(
        recipe.source,
        task=replace(recipe.task, rows=2000),
        limits=replace(recipe.limits, parameters=20_000),
    )

    def fail(*args: object, **kwargs: object):
        raise AssertionError("population arrays must not be allocated")

    monkeypatch.setattr(tabicl_population_network, "draw_source_root_batch_reference", fail)
    with pytest.raises(ValueError, match="limit"):
        p.sample_tabicl_population_network(
            source,
            recipe.plan,
            recipe.roots,
            seed=33,
            task_id=1,
            population_rng=np.random.default_rng(11),
            activation_rng=np.random.default_rng(12),
        )
