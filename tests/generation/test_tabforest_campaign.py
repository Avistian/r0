"""Versioned coverage expansion preserves old plans and distinguishes frozen tasks."""

import json
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from r0.modules import generation as g
from r0.modules import priors as p


def campaign() -> g.CoveragePlan:
    return g.generator_campaign(
        version="generator-campaign-candidate-v2",
        total=280,
        minimum_per_stratum=2,
        shard_size=2,
        causal_limits=p.CausalLimits(parameters=8_000_000, working_bytes=1024**3),
    )


def test_v1_identity_is_unchanged_and_v2_preserves_all_families() -> None:
    legacy = g.generator_campaign(total=264, minimum_per_stratum=2, shard_size=2)
    assert legacy.identity == "73c76cc629c2ee2b14bdc2e0126e4ebb0bd5b4ca30c2a9f1d6a102612485eef2"
    expanded = campaign()
    assert len(expanded.strata) == 140
    assert {s.key for s in legacy.strata} < {s.key for s in expanded.strata}
    reopened = g.coverage_plan_from_json(expanded.to_json())
    assert reopened.to_json() == expanded.to_json()
    large = replace(
        expanded, total=100_000_000, strata=tuple(replace(s, minimum=1000) for s in expanded.strata)
    )
    allocations = g.coverage_allocations(large)
    assert sum(a.count for a in allocations) == 100_000_000
    assert min(a.count for a in allocations) >= 1000
    assert all(
        a.start + a.count == b.start for a, b in zip(allocations, allocations[1:], strict=False)
    )
    source = next(s for s in expanded.strata if s.key == "fitted-tree.tabforest-mixed.source-batch")
    assert isinstance(source.request.recipe, p.TabForestRecipe)
    assert source.request.recipe.rows == 10000
    assert dict(source.tags)["task"] == "sampled-classification"


def test_fresh_gate_requires_new_fitting_not_just_new_task_ids() -> None:
    plan = campaign()
    source = next(s for s in plan.strata if s.key == "fitted-tree.tabforest-numeric.small-context")
    first = p.generate_task(source.request.recipe, seed=30, task_id=0)
    second = p.generate_task(source.request.recipe, seed=30, task_id=2)
    a = p.recipe_from_dict(json.loads(first.recipe_json)["recipe"])
    b = p.recipe_from_dict(json.loads(second.recipe_json)["recipe"])
    assert isinstance(a, p.RealizedTabForestRecipe)
    assert isinstance(b, p.RealizedTabForestRecipe)
    assert a.fit.inputs != b.fit.inputs
    assert a.fit.function != b.fit.function
    assert not torch.equal(first.inputs, second.inputs)
    with pytest.raises(ValueError, match="independent-source"):
        g.CoveragePlan(
            (replace(source, request=replace(source.request, recipe=a, seed=30, start=0)),), 2
        )


@pytest.mark.parametrize("family", ["tabforest-numeric", "tabforest-mixed"])
def test_campaign_binary_shards_generate_and_resume(tmp_path: Path, family: str) -> None:
    plan = campaign()
    allocation = next(
        a for a in g.coverage_allocations(plan) if a.key == f"fitted-tree.{family}.binary"
    )
    result = g.run_coverage_shard(plan, allocation.first_shard, tmp_path)
    assert result.returncode == 0, result.stderr
    assert result.summary is not None
    assert result.summary["generated"] == 2
    tasks = [t for path in tmp_path.rglob("data-*.zip") for t in g.load_group(path)]
    assert len(tasks) == 2
    assert all(t.task_type == "binary" for t in tasks)
    assert len({t.source_task_id for t in tasks}) == 2
    resumed = g.run_coverage_shard(plan, allocation.first_shard, tmp_path)
    assert resumed.returncode == 0, resumed.stderr
    assert resumed.summary is not None
    assert resumed.summary["generated"] == 0
