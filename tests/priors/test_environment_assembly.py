"""Equal-budget environment mixing preserves source identities and learner schema."""

import json
from dataclasses import asdict, replace
from pathlib import Path

import pytest
import torch
from test_reweighted_environment import source

from r0.modules import priors as p


def test_assembly_balances_each_split_and_replays_unchanged_member_rows():
    base = source()
    recipe = p.EnvironmentAssemblyRecipe(
        base,
        (
            p.EnvironmentWeightPlan(method="label", pool_rows=64),
            p.EnvironmentWeightPlan(method="conditional", pool_rows=64, seed=3),
        ),
    )
    task = p.generate_task(recipe, seed=7, task_id=2)
    card = json.loads(task.mechanism_json)
    assert card["support_counts"] == [3, 3, 2]
    assert card["query_counts"] == [3, 3, 2]
    assert len(task.context_indices) == 8
    assert len(task.query_indices) == 8
    assert task.inputs.shape == (16, 1)
    assert task.probabilities is None
    for environment, seed in enumerate(card["environment_seeds"]):
        member_recipe = base
        if environment:
            plan = recipe.environments[environment - 1]
            assert isinstance(plan, p.EnvironmentWeightPlan)
            member_recipe = p.ReweightedEnvironmentRecipe(base, plan)
        member = p.generate_task(member_recipe, seed=seed, task_id=2)
        for output, (owner, row) in enumerate(card["row_sources"]):
            if owner == environment:
                assert torch.equal(task.inputs[output], member.inputs[row])
                assert torch.equal(task.targets[output], member.targets[row])
    decoded = p.recipe_from_dict(json.loads(json.dumps(asdict(recipe))))
    assert decoded == recipe
    assert p.generate_task(decoded, seed=7, task_id=2).recipe_json == task.recipe_json


def test_assembly_accepts_fresh_hard_and_soft_environments_with_propagated_targets():
    base = source("regression")
    hard = p.CausalInterventionRecipe(
        base, (p.HardIntervention(0, channels=(0,), values=(2.0,)),), mode="population"
    )
    soft = p.CausalInterventionRecipe(
        base,
        (p.SoftIntervention(0, function=p.FrozenLinearFunction(((2.0,),))),),
        mode="population",
    )
    recipe = p.EnvironmentAssemblyRecipe(base, (hard, soft))
    task = p.generate_task(recipe, seed=5, task_id=1)
    card = json.loads(task.mechanism_json)
    hard_rows = [i for i, (owner, _) in enumerate(card["row_sources"]) if owner == 1]
    assert len(hard_rows) == 6
    assert torch.equal(task.inputs[hard_rows], torch.full((6, 1), 2.0, dtype=torch.float64))
    assert torch.equal(task.scores[hard_rows], torch.full((6, 1), 2.0, dtype=torch.float64))
    decoded = p.recipe_from_dict(json.loads(json.dumps(asdict(recipe))))
    assert decoded == recipe


def test_assembly_public_save_online_resume_and_inspection(tmp_path: Path):
    from r0.modules import generation as g

    recipe = p.EnvironmentAssemblyRecipe(
        source(), (p.EnvironmentWeightPlan(method="conditional", pool_rows=64),)
    )
    request = g.RunRequest(recipe, seed=7, count=2, max_seconds=30, max_bytes=8_000_000)
    result = g.run_generation(request, tmp_path / "saved")
    assert result.completed == 2
    with g.OnlineDatasetStream(request, workers=1) as stream:
        for path in sorted((tmp_path / "saved").rglob("data-*.zip")):
            for saved in g.load_group(path):
                item = next(stream)
                assert torch.equal(saved.inputs, item.task.inputs)
                assert torch.equal(saved.targets, item.task.targets)
                assert saved.recipe_json == item.task.recipe_json
                trace = p.explain_generation(saved, (0, 3))
                assert trace["environment_count"] == 2
                assert trace["target_max_error"] == 0
                stream.acknowledge(item.task_id, used_for_training=False)
        assert stream.state_dict()["trained"] == 0
    assert g.run_generation(request, tmp_path / "saved").attempted == 0


def test_assembly_refuses_unbalanced_small_splits_and_matched_or_target_edits():
    base = source()
    plans = (p.EnvironmentWeightPlan(pool_rows=64),) * 3
    with pytest.raises(ValueError, match="context and query"):
        p.EnvironmentAssemblyRecipe(replace(base, task=replace(base.task, context_rows=3)), plans)
    matched = p.CausalInterventionRecipe(
        base, (p.HardIntervention(0, channels=(0,), values=(2.0,)),)
    )
    with pytest.raises(ValueError, match="fresh population"):
        p.EnvironmentAssemblyRecipe(base, (matched,))
    label = p.CausalInterventionRecipe(
        base, (p.HardIntervention(1, channels=(0,), values=(2.0,)),), mode="population"
    )
    with pytest.raises(ValueError, match="non-label"):
        p.EnvironmentAssemblyRecipe(base, (label,))


def test_assembly_inspection_rejects_modified_values_and_provenance():
    task = p.generate_task(p.EnvironmentAssemblyRecipe(source()), seed=5, task_id=1)
    with pytest.raises(ValueError, match="differ from replay"):
        p.explain_generation(replace(task, inputs=task.inputs + 1), (0,))
    card = json.loads(task.mechanism_json)
    card["row_sources"][0][1] = -1
    with pytest.raises(ValueError, match="differ from replay"):
        p.explain_generation(replace(task, mechanism_json=json.dumps(card)), (0,))
