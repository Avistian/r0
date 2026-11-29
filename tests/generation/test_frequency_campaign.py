"""Frequency coverage is explicit, replayable, fresh and resumable."""

import json
from dataclasses import replace
from pathlib import Path

import pytest

from r0.modules import generation as g
from r0.modules import priors as p


def campaign() -> g.CoveragePlan:
    return g.generator_campaign(
        version="generator-campaign-candidate-v6",
        total=744,
        minimum_per_stratum=2,
        shard_size=2,
    )


def test_frequency_campaign_complete_grid_and_quota_roundtrip() -> None:
    plan = campaign()
    assert len(plan.strata) == 372
    cells = [s for s in plan.strata if dict(s.tags)["group"] == "frequency"]
    assert len(cells) == 128
    combinations: set[tuple[str, str, str]] = set()
    for cell in cells:
        assert cell.request.construction is not None
        controls = json.loads(cell.request.construction.controls_json)
        tags = dict(cell.tags)
        combinations.add((tags["family"], tags["shape"], controls["population"]))
        assert controls["source"]["request"]["target_vocabulary"] == []
        assert isinstance(cell.request.recipe, p.LinearRecipe)
        assert len(controls["prior"]["concentration"]) == cell.request.recipe.classes
        assert tags["provenance"] == "r0-quantile-adapter"
    assert len(combinations) == 128
    assert g.coverage_plan_from_json(plan.to_json()).to_json() == plan.to_json()
    large = replace(plan, total=100_000_000)
    assert sum(a.count for a in g.coverage_allocations(large)) == 100_000_000
    old = g.generator_campaign(
        version="generator-campaign-candidate-v5", total=488, minimum_per_stratum=2, shard_size=2
    )
    assert [s.key for s in plan.strata[:244]] == [s.key for s in old.strata]
    assert [s.request for s in plan.strata[:244]] == [s.request for s in old.strata]


@pytest.mark.parametrize("population", ["support", "population"])
def test_frequency_campaign_guarded_generation_and_resume(tmp_path: Path, population: str) -> None:
    plan = campaign()
    allocation = next(
        a
        for a in g.coverage_allocations(plan)
        if a.key == f"frequency.lin-warmup.multiclass-asymmetric-{population}"
    )
    first = g.run_coverage_shard(plan, allocation.first_shard, tmp_path)
    assert first.returncode == 0, first.stderr
    tasks = [t for path in tmp_path.rglob("data-*.zip") for t in g.load_group(path)]
    assert len(tasks) == len({t.source_task_id for t in tasks}) == 2
    assert all(t.target_origin == "adapter-v1" for t in tasks)
    resumed = g.run_coverage_shard(plan, allocation.first_shard, tmp_path)
    assert resumed.returncode == 0, resumed.stderr
    assert resumed.summary is not None
    assert resumed.summary["generated"] == 0
