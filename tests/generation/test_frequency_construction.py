"""Frequency adaptation follows a newly sampled source graph for each task ID."""

import json
from dataclasses import asdict, replace
from pathlib import Path

import pytest

from r0.modules import generation as g
from r0.modules import priors as p
from r0.modules.generation.lib.requests import record_matches, selected_recipe


def request(typed: bool, warmup: bool) -> g.RunRequest:
    filename = "actual-typed-batch-graph-cpu.json" if typed else "actual-batch-graph-cpu.json"
    base = g.load_request(Path("configs/generation") / filename)
    assert base.construction is not None
    controls = json.loads(base.construction.controls_json)
    if typed:
        controls["request"]["target_vocabulary"] = []
    controls["ensure_iid"] = warmup
    source = replace(base.construction, controls_json=json.dumps(controls))
    construction = g.class_frequency_construction(source, p.ClassFrequencyPrior((0.5, 1.0, 2.0)))
    return g.RunRequest(
        p.recipe_from_dict(construction.task_record()),
        seed=31,
        count=2,
        max_seconds=90,
        max_bytes=16_000_000,
        group_size=1,
        construction=construction,
    )


@pytest.mark.parametrize("typed", [False, True])
@pytest.mark.parametrize("warmup", [False, True])
def test_constructed_sources_are_distinct_and_request_bound(typed: bool, warmup: bool) -> None:
    run = request(typed, warmup)
    first = selected_recipe(run, 0)
    second = selected_recipe(run, 1)
    assert isinstance(first, p.ClassFrequencyRecipe)
    assert isinstance(second, p.ClassFrequencyRecipe)
    assert first.base != second.base
    task = p.generate_task(first, seed=31, task_id=0)
    assert g.request_from_dict(json.loads(json.dumps(asdict(run)))) == run
    plan = g.CoveragePlan(
        (g.CoverageStratum("frequency", replace(run, count=1)),), total=2, shard_size=1
    )
    assert g.coverage_plan_from_json(plan.to_json()).identity == plan.identity
    assert p.validate_class_frequency_task(task) == first
    assert record_matches(json.loads(task.recipe_json), run, 0)
    assert not record_matches(json.loads(task.recipe_json), run, 1)
    assert run.construction is not None
    changed_source = replace(
        run, construction=replace(run.construction, seed=run.construction.seed + 1)
    )
    assert not record_matches(json.loads(task.recipe_json), changed_source, 0)


def test_guarded_frequency_campaign_save_and_resume(tmp_path: Path) -> None:
    run = request(True, True)
    plan = g.CoveragePlan(
        (g.CoverageStratum("frequency", replace(run, count=1)),), total=2, shard_size=2
    )
    first = g.run_coverage_shard(plan, 0, tmp_path, workers=2)
    assert first.returncode == 0, first.stderr
    tasks = [t for path in tmp_path.rglob("data-*.zip") for t in g.load_group(path)]
    assert len(tasks) == len({t.source_task_id for t in tasks}) == 2
    assert all(t.feature_schema for t in tasks)
    resumed = g.run_coverage_shard(plan, 0, tmp_path)
    assert resumed.returncode == 0, resumed.stderr
    assert resumed.summary is not None
    assert resumed.summary["generated"] == 0


def test_unqualified_or_classification_sources_and_gpu_rejected() -> None:
    base = g.load_request(Path("configs/generation/actual-typed-batch-graph-cpu.json"))
    assert base.construction is not None
    with pytest.raises(ValueError, match="regression"):
        g.class_frequency_construction(base.construction, p.ClassFrequencyPrior((1.0, 1.0)))
    with pytest.raises(ValueError, match="fresh"):
        g.class_frequency_construction(
            g.GraphConstruction('{"topology":"network"}', 31), p.ClassFrequencyPrior((1.0, 1.0))
        )
    with pytest.raises(ValueError, match="CPU"):
        replace(request(False, False), device="cuda")


@pytest.mark.parametrize("name", ["sampled-mixed-tree-cpu.json", "sampled-tree-ensemble-cpu.json"])
def test_tree_source_construction_is_reconstructed_per_task(name: str) -> None:
    source = g.load_request(Path("configs/generation") / name)
    assert source.construction is not None
    construction = g.class_frequency_construction(
        source.construction, p.ClassFrequencyPrior((1.0, 2.0))
    )
    run = g.RunRequest(
        p.recipe_from_dict(construction.task_record()),
        seed=source.seed,
        count=2,
        max_seconds=90,
        max_bytes=16_000_000,
        construction=construction,
    )
    first = selected_recipe(run, 0)
    second = selected_recipe(run, 1)
    assert isinstance(first, p.ClassFrequencyRecipe)
    assert isinstance(second, p.ClassFrequencyRecipe)
    assert first.base != second.base
    task = p.generate_task(first, seed=run.seed, task_id=0)
    p.validate_class_frequency_task(task)
    assert record_matches(json.loads(task.recipe_json), run, 0)


def test_per_task_network_source_preserves_explicit_resampling() -> None:
    plan = g.generator_campaign(total=264, minimum_per_stratum=2, shard_size=2)
    source = next(s.request for s in plan.strata if s.key == "network.dense.small-context")
    assert source.construction is not None
    construction = g.class_frequency_construction(
        source.construction, p.ClassFrequencyPrior((1.0, 2.0))
    )
    run = g.RunRequest(
        p.recipe_from_dict(construction.task_record()),
        seed=31,
        count=2,
        max_seconds=90,
        max_bytes=16_000_000,
        construction=construction,
    )
    first = selected_recipe(run, 0)
    second = selected_recipe(run, 1)
    assert isinstance(first, p.ClassFrequencyRecipe)
    assert isinstance(second, p.ClassFrequencyRecipe)
    assert first.base != second.base
    p.validate_class_frequency_task(p.generate_task(first, seed=31, task_id=0))
