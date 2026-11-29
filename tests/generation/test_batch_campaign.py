"""Actual-row source constructions participate in fresh-source campaign quotas."""

import json
from dataclasses import replace
from pathlib import Path

import pytest

from r0.modules import generation as g
from r0.modules import priors as p
from r0.modules.generation.lib.requests import selected_recipe


@pytest.mark.parametrize("prefix", ["actual", "warmup"])
@pytest.mark.parametrize("typed", ["", "typed-"])
def test_fresh_batch_construction_admitted_but_retained_population_rejected(
    prefix: str, typed: str
) -> None:
    request = replace(
        g.load_request(Path(f"configs/generation/{prefix}-{typed}batch-graph-cpu.json")),
        count=1,
        start=0,
    )
    plan = g.CoveragePlan((g.CoverageStratum("batch", request),), total=2, shard_size=1)
    assert g.coverage_plan_from_json(plan.to_json()).identity == plan.identity
    frozen = replace(request, recipe=selected_recipe(request, 0), construction=None)
    with pytest.raises(ValueError, match="independent"):
        g.CoveragePlan((g.CoverageStratum("retained", frozen),), total=2)


def campaign() -> g.CoveragePlan:
    return g.generator_campaign(
        version="generator-campaign-candidate-v5",
        total=488,
        minimum_per_stratum=2,
        shard_size=2,
        causal_limits=p.CausalLimits(parameters=8_000_000, working_bytes=1024**3),
    )


def test_batch_campaign_cross_product_and_plan_roundtrip() -> None:
    plan = campaign()
    assert len(plan.strata) == 244
    cells = [s for s in plan.strata if dict(s.tags)["group"] == "actual-batch"]
    assert len(cells) == 48
    combinations: set[tuple[str, str, bool]] = set()
    modes: set[str] = set()
    for cell in cells:
        assert cell.request.construction is not None
        controls = json.loads(cell.request.construction.controls_json)
        request = controls["request"]
        combinations.add(
            (
                request["function_prior"]["functions"],
                dict(cell.tags)["task"],
                controls["ensure_iid"],
            )
        )
        modes.update(request["converter_prior"]["modes"])
        assert request["rows"] == request["calibration_rows"]
    assert len(combinations) == 48
    assert len(modes) == 7
    assert g.coverage_plan_from_json(plan.to_json()).to_json() == plan.to_json()
    large = replace(plan, total=100_000_000)
    assert sum(a.count for a in g.coverage_allocations(large)) == 100_000_000


@pytest.mark.parametrize("lifecycle", ["first", "warmup"])
def test_batch_campaign_guarded_shard_and_resume(tmp_path: Path, lifecycle: str) -> None:
    plan = campaign()
    allocation = next(
        a for a in g.coverage_allocations(plan) if a.key == f"actual-batch.lin-{lifecycle}.binary"
    )
    first = g.run_coverage_shard(plan, allocation.first_shard, tmp_path)
    assert first.returncode == 0, first.stderr
    tasks = [t for path in tmp_path.rglob("data-*.zip") for t in g.load_group(path)]
    assert len(tasks) == len({t.source_task_id for t in tasks}) == 2
    assert all(t.target_origin == "native-variable-v1" for t in tasks)
    resumed = g.run_coverage_shard(plan, allocation.first_shard, tmp_path)
    assert resumed.returncode == 0, resumed.stderr
    assert resumed.summary is not None
    assert resumed.summary["generated"] == 0
