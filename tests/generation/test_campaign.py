"""Candidate portfolio quotas retain task regimes, identity and guarded resume."""

import json
from pathlib import Path

import pytest

from r0.modules import generation as g
from r0.modules import priors as p


def test_campaign_explicit_resource_profile_changes_identity_not_allocations() -> None:
    limits = p.CausalLimits(parameters=8_000_000, working_bytes=1024**3)
    default = g.generator_campaign(total=264, minimum_per_stratum=2, shard_size=2)
    expanded = g.generator_campaign(
        total=264, minimum_per_stratum=2, shard_size=2, causal_limits=limits
    )
    assert default.identity != expanded.identity
    assert g.coverage_allocations(default) == g.coverage_allocations(expanded)
    restored = g.coverage_plan_from_json(expanded.to_json())
    assert restored.identity == expanded.identity
    assert all(s.request.causal_limits == limits for s in restored.strata)
    assert all(s.request.causal_limits is None for s in default.strata)


@pytest.mark.parametrize("key", ["structural.tree.wide-noisy", "network.dense.rare-multiclass"])
def test_expanded_resource_shard_saves_and_resumes(tmp_path: Path, key: str) -> None:
    plan = g.generator_campaign(
        total=264,
        minimum_per_stratum=2,
        shard_size=2,
        causal_limits=p.CausalLimits(parameters=8_000_000, working_bytes=1024**3),
    )
    allocation = next(a for a in g.coverage_allocations(plan) if a.key == key)
    first = g.run_coverage_shard(plan, allocation.first_shard, tmp_path)
    assert first.returncode == 0, first.stderr
    saved = [t for archive in tmp_path.rglob("data-*.zip") for t in g.load_group(archive)]
    assert {json.loads(t.recipe_json)["task_id"] for t in saved} == {
        allocation.start,
        allocation.start + 1,
    }
    resumed = g.run_coverage_shard(plan, allocation.first_shard, tmp_path)
    assert resumed.returncode == 0, resumed.stderr
    assert resumed.summary is not None
    assert resumed.summary["generated"] == 0


def test_campaign_100m_identity_floors_and_global_partition() -> None:
    plan = g.generator_campaign()
    allocations = g.coverage_allocations(plan)
    assert sum(a.count for a in allocations) == 100_000_000
    assert min(a.count for a in allocations) >= 1000
    assert all(
        b.start == a.start + a.count for a, b in zip(allocations[:-1], allocations[1:], strict=True)
    )
    assert g.coverage_plan_from_json(plan.to_json()).to_json() == plan.to_json()
    assert g.generator_campaign(seed=31).identity != plan.identity
    assert {dict(s.tags)["task"] for s in plan.strata} == {"binary", "multiclass", "regression"}
    shapes = [s.request.recipe for s in plan.strata if isinstance(s.request.recipe, p.LinearRecipe)]
    assert len(shapes) == len(plan.strata)
    assert any(task.context_rows < task.features for task in shapes)
    assert any(task.class_offsets for task in shapes)
    with pytest.raises(ValueError, match="minimums"):
        g.generator_campaign(total=100)
    with pytest.raises(ValueError, match="version"):
        g.generator_campaign(version="unknown")


@pytest.mark.parametrize(
    "key",
    [
        "network.dense.rare-multiclass",
        "ensemble.dirichlet.binary",
        "structural.mlp.rare-multiclass",
    ],
)
def test_campaign_selected_shard_persists_and_resumes(tmp_path: Path, key: str) -> None:
    plan = g.generator_campaign(total=264, minimum_per_stratum=2, shard_size=2)
    allocation = next(a for a in g.coverage_allocations(plan) if a.key == key)
    first = g.run_coverage_shard(plan, allocation.first_shard, tmp_path)
    assert first.returncode == 0, first.stderr
    saved = [t for archive in tmp_path.rglob("data-*.zip") for t in g.load_group(archive)]
    assert len(saved) == 2
    assert {json.loads(t.recipe_json)["task_id"] for t in saved} == {
        allocation.start,
        allocation.start + 1,
    }
    assert all(len(t.classes) in (2, 5) for t in saved)
    resumed = g.run_coverage_shard(plan, allocation.first_shard, tmp_path)
    assert resumed.returncode == 0, resumed.stderr
    assert resumed.summary is not None
    assert resumed.summary["generated"] == 0
