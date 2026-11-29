"""Mitra coverage spans fitted backends and tasks without changing old campaign identities."""

import json
from dataclasses import replace
from pathlib import Path

from r0.modules import generation as g
from r0.modules import priors as p


def campaign(version: str = "generator-campaign-candidate-v3", total: int = 344) -> g.CoveragePlan:
    return g.generator_campaign(
        version=version,
        total=total,
        minimum_per_stratum=2,
        shard_size=2,
        causal_limits=p.CausalLimits(parameters=8_000_000, working_bytes=1024**3),
    )


def test_v3_retains_old_cells_and_allocates_100m_with_floors() -> None:
    old = campaign("generator-campaign-candidate-v2", 280)
    assert old.identity == "12167a08e37108f088485becac72c8e70c78c1abf114c58cd5b2d290613622b3"
    expanded = campaign()
    assert len(expanded.strata) == 172
    assert {s.key for s in old.strata} < {s.key for s in expanded.strata}
    assert all(s.minimum == 2 for s in expanded.strata)
    strata = [s for s in expanded.strata if dict(s.tags)["group"] == "mitra"]
    assert len(strata) == 32
    variants: set[tuple[str, str]] = set()
    for s in strata:
        recipe = s.request.recipe
        assert isinstance(recipe, p.MitraRecipe)
        variants.add((recipe.plan.family, recipe.task.task_type))
        assert recipe.plan.output_width == 1
    assert variants == {
        (f, t)
        for f in ("dt", "extra_trees", "rf", "gbdt")
        for t in ("regression", "binary", "multiclass")
    }
    assert g.coverage_plan_from_json(expanded.to_json()).to_json() == expanded.to_json()
    large = replace(
        expanded, total=100_000_000, strata=tuple(replace(s, minimum=1000) for s in expanded.strata)
    )
    allocations = g.coverage_allocations(large)
    assert sum(a.count for a in allocations) == 100_000_000
    assert min(a.count for a in allocations) >= 1000


def test_mitra_guarded_shard_and_resume(tmp_path: Path) -> None:
    plan = campaign()
    allocation = next(a for a in g.coverage_allocations(plan) if a.key == "mitra.rf-mixed.binary")
    result = g.run_coverage_shard(plan, allocation.first_shard, tmp_path)
    assert result.returncode == 0, result.stderr
    assert result.summary is not None
    assert result.summary["generated"] == 2
    tasks = [t for path in tmp_path.rglob("data-*.zip") for t in g.load_group(path)]
    assert len(tasks) == 2
    assert all(t.task_type == "binary" for t in tasks)
    fits = [p.recipe_from_dict(json.loads(t.recipe_json)["recipe"]) for t in tasks]
    assert all(isinstance(f, p.RealizedMitraRecipe) for f in fits)
    assert tasks[0].source_task_id != tasks[1].source_task_id
    resumed = g.run_coverage_shard(plan, allocation.first_shard, tmp_path)
    assert resumed.returncode == 0, resumed.stderr
    assert resumed.summary is not None
    assert resumed.summary["generated"] == 0
