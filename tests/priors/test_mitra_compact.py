"""Public CPU replay and fit isolation for the bounded Mitra profile."""

import json
from dataclasses import replace

import pytest
import torch

from r0.modules import generation as g
from r0.modules import priors as p


@pytest.mark.parametrize("family", ["dt", "rf", "extra_trees", "gbdt"])
def test_fixed_fit_split_independence_and_replay(family: str) -> None:
    request = p.MitraRecipe(
        plan=p.PopulationTreePlan(
            family=family, task="classification", input_width=8, version="mitra-fit128-plan-r0-v1"
        ),
        version="mitra-fit128-request-r0-v1",
    )
    task = p.generate_task(request, seed=173, task_id=0)
    split = p.generate_task(replace(request, context_rows=16, split=1), seed=173, task_id=0)
    assert task.source_task_id == split.source_task_id
    assert torch.equal(task.targets, split.targets)
    assert torch.equal(task.inputs, split.inputs)
    assert task.episode_id != split.episode_id
    record = json.loads(task.recipe_json)["recipe"]
    pop = record["population"]
    assert "inputs" not in pop
    assert len(pop["fit"]["inputs"]) == 128
    assert len(pop["fit"]["targets"]) == 128
    replay = p.generate_task(p.recipe_from_dict(record), seed=173, task_id=0)
    assert task.recipe_json == replay.recipe_json
    assert torch.equal(task.inputs, replay.inputs)
    assert torch.equal(task.targets, replay.targets)
    pop["fit"]["function"]["outputs"][0]["trees"][0]["thresholds"][0] += 1.0
    with pytest.raises(ValueError, match="digest"):
        p.recipe_from_dict(record)


@pytest.mark.parametrize("n", [25000, 60000])
def test_large_family_generation(n: int) -> None:
    entry = g.production_family_components(profile="mitra-fit128-v1")["fitted-tree/dt"]
    req = g.dataset_family_request(
        task=p.LinearRecipe(version="linear-production-v1"),
        shape=p.TabICLShapeOptions(
            min_features=8,
            max_features=8,
            max_seq_len=n,
            min_train_size=0.5,
            max_train_size=0.5,
            version="tabicl-9530bd6-shape-large-rows-v1",
        ),
        mechanism=entry["mechanism"],
        seed=173,
        count=1,
        causal_limits=p.CausalLimits(**entry["causal_limits"]),
    )
    item = g.generate_requested_task(req, 0)
    assert item.training_eligible
    assert item.task.inputs.shape == (n, 8)
    assert len(item.task.context_indices) == n // 2


def test_legacy_parity_and_explicit_refusals() -> None:
    plan = p.PopulationTreePlan(family="rf", input_width=5)
    mixed = p.MixedFitPopulation(categorical_fraction=(0.5, 0.5), probabilities="dirichlet-r0")
    old = p.MitraRecipe(plan, mixed)
    new = replace(
        old,
        version="mitra-fit128-request-r0-v1",
        plan=replace(plan, version="mitra-fit128-plan-r0-v1"),
    )
    legacy = p.generate_task(old, seed=53, task_id=5)
    compact = p.generate_task(new, seed=53, task_id=5)
    assert legacy.source_task_id != compact.source_task_id
    assert legacy.feature_schema == compact.feature_schema
    assert torch.equal(legacy.inputs, compact.inputs)
    assert torch.equal(legacy.targets, compact.targets)
    with pytest.raises(ValueError, match="invalid Mitra"):
        replace(old, rows=25000)
    with pytest.raises(ValueError, match="invalid Mitra"):
        replace(new, rows=60001)
    with pytest.raises(ValueError, match="128 training"):
        replace(new.plan, rows=129)
    with pytest.raises(ValueError, match="envelope"):
        replace(new.plan, input_width=513)
    with pytest.raises(ValueError, match="envelope"):
        replace(old.plan, input_width=257)
    with pytest.raises(ValueError, match="limit"):
        replace(new, limits=p.CausalLimits(working_bytes=1))
    with pytest.raises(ValueError, match="limit"):
        p.recipe_from_dict(
            json.loads(compact.recipe_json)["recipe"], limits=p.CausalLimits(parameters=1)
        )


@pytest.mark.parametrize("family", ["dt", "rf", "extra_trees", "gbdt"])
@pytest.mark.parametrize("classes", [0, 3])
def test_compact_family_preserves_fp32_during_generation_and_replay(
    family: str, classes: int
) -> None:
    entry = g.production_family_components(profile="mitra-fit128-v1")[f"fitted-tree/{family}"]
    request = g.dataset_family_request(
        task=p.LinearRecipe(
            version="linear-fp32-v1",
            task_type="multiclass" if classes else "regression",
            classes=classes,
        ),
        shape=p.TabICLShapeOptions(min_features=8, max_features=8, max_seq_len=64),
        mechanism=entry["mechanism"],
        seed=173,
        count=1,
        causal_limits=p.CausalLimits(**entry["causal_limits"]),
    )
    task = g.generate_requested_task(request, 0).task
    record = json.loads(task.recipe_json)
    fit = record["recipe"]["population"]["fit"]
    assert task.inputs.dtype == task.scores.dtype == torch.float32
    assert task.targets.dtype == (torch.long if classes else torch.float32)
    assert fit["plan"]["version"] == "mitra-fit128-plan-fp32-v1"
    assert all(draw["dtype"] in ("<f4", "<i8") for draw in fit["raw_draws"])
    assert fit["function"]["traversal"] == "finite-float32-leq-float32-v1"
    assert len(fit["inputs"]) == 128
    replay = p.generate_task(
        p.recipe_from_dict(record["recipe"]), seed=record["seed"], task_id=record["task_id"]
    )
    assert replay.inputs.dtype == torch.float32
    assert torch.equal(task.inputs, replay.inputs)
    assert torch.equal(task.targets, replay.targets)
    assert torch.equal(task.scores, replay.scores)
    assert g.explain_requested_task(request, task, [0])["nodes"]
