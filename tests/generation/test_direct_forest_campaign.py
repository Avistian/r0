"""Direct forest campaign cells preserve source differences and prior versions."""

from dataclasses import replace
from pathlib import Path

from r0.modules import generation as g
from r0.modules import priors as p


def campaign() -> g.CoveragePlan:
    return g.generator_campaign(
        version="generator-campaign-candidate-v4",
        total=392,
        minimum_per_stratum=2,
        shard_size=2,
        causal_limits=p.CausalLimits(parameters=8_000_000, working_bytes=1024**3),
    )


def test_direct_source_cross_product_and_100m_allocation() -> None:
    prior = g.generator_campaign(
        version="generator-campaign-candidate-v3",
        total=344,
        minimum_per_stratum=2,
        shard_size=2,
        causal_limits=p.CausalLimits(parameters=8_000_000, working_bytes=1024**3),
    )
    assert prior.identity == "6d8ba9e87530d83ee8ffd81170fda9363dcfb95c72b5e830e117c2fd444883ff"
    plan = campaign()
    assert len(plan.strata) == 196
    cells = [s for s in plan.strata if dict(s.tags)["group"] == "direct-forest"]
    assert len(cells) == 24
    variants: set[tuple[str, str, str, bool]] = set()
    for cell in cells:
        request = cell.request.recipe
        assert isinstance(request, p.DirectForestRecipe)
        variants.add(
            (
                request.plan.source,
                request.plan.lifecycle,
                request.task.task_type,
                request.features.categorical_fraction != (0.0, 0.0),
            )
        )
        if request.plan.lifecycle == "fresh-forest-per-row":
            assert request.plan.populations == request.rows
        else:
            assert request.plan.populations == 1
    assert len(variants) == 24
    restored = g.coverage_plan_from_json(plan.to_json())
    assert restored.to_json() == plan.to_json()
    large = replace(
        plan, total=100_000_000, strata=tuple(replace(s, minimum=1000) for s in plan.strata)
    )
    allocations = g.coverage_allocations(large)
    assert sum(a.count for a in allocations) == 100_000_000
    assert min(a.count for a in allocations) >= 1000


def test_direct_reference_guarded_shard_and_resume(tmp_path: Path) -> None:
    plan = campaign()
    allocation = next(
        a
        for a in g.coverage_allocations(plan)
        if a.key == "direct-forest.algorithm4-per-row-mixed.multiclass"
    )
    result = g.run_coverage_shard(plan, allocation.first_shard, tmp_path)
    assert result.returncode == 0, result.stderr
    assert result.summary is not None
    assert result.summary["generated"] == 2
    assert len([t for path in tmp_path.rglob("data-*.zip") for t in g.load_group(path)]) == 2
    resumed = g.run_coverage_shard(plan, allocation.first_shard, tmp_path)
    assert resumed.returncode == 0, resumed.stderr
    assert resumed.summary is not None
    assert resumed.summary["generated"] == 0
