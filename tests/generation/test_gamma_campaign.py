"""Gamma campaign choices have explicit quotas, typed output and replay custody."""

import hashlib
import json
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from r0.modules import generation as g
from r0.modules import priors as p
from r0.modules.generation.lib.campaign_gamma import gamma_campaign_strata
from r0.modules.generation.lib.requests import generate_requested

MODES = (
    "neighbor_id",
    "neighbor_disc",
    "neighbor_func",
    "neighbor_int",
    "softmax_id",
    "softmax_disc",
    "softmax_int",
)
LAWS = ("normal", "uniform", "laplace", "student_t")
FAMILIES = (*MODES, *(f"prototype-{a}-{b}" for a in LAWS for b in LAWS))


def cells() -> tuple[g.CoverageStratum, ...]:
    return gamma_campaign_strata(seed=30, minimum=2, limits=None, version="test")


def test_gamma_grid_counts_and_quota_roundtrip() -> None:
    plan = g.generator_campaign(
        version="generator-campaign-candidate-v8", total=1408, minimum_per_stratum=2, shard_size=2
    )
    previous = g.generator_campaign(
        version="generator-campaign-candidate-v7", total=856, minimum_per_stratum=2, shard_size=2
    )
    assert len(plan.strata) == 704
    assert [c.request for c in plan.strata[:428]] == [c.request for c in previous.strata]
    actual: set[tuple[str, str, str, str]] = set()
    for cell in plan.strata[428:]:
        assert cell.request.construction is not None
        controls = json.loads(cell.request.construction.controls_json)
        assert controls["topology"] == "per-task"
        request = controls["source"]["request"]
        tags = dict(cell.tags)
        template = request["template"]
        prior = request["feature_priors"][0]
        regime = "small" if template["rows"] == 32 else "broad"
        actual.add((tags["family"], prior["rounding"], tags["task"], regime))
        assert (request["target_prior"] is not None) == (tags["task"] == "sampled-classification")
        assert all(
            (entry is None) == (i % 2 == 1) for i, entry in enumerate(request["feature_priors"])
        )
        if tags["family"].startswith("prototype-"):
            _, center, embedding = tags["family"].split("-")
            assert template["converter_prior"]["center_law"] == center
            assert template["converter_prior"]["embedding_law"] == embedding
    assert actual == {
        (f, r, t, s)
        for f in FAMILIES
        for r in ("nearest-even", "floor", "ceil")
        for t in ("regression", "sampled-classification")
        for s in ("small", "broad")
    }
    assert g.coverage_plan_from_json(plan.to_json()).to_json() == plan.to_json()
    large = replace(
        plan, total=100_000_000, strata=tuple(replace(s, minimum=1000) for s in plan.strata)
    )
    allocations = g.coverage_allocations(large)
    assert sum(a.count for a in allocations) == 100_000_000
    assert min(a.count for a in allocations) >= 1000


@pytest.mark.parametrize("family", FAMILIES)
def test_gamma_families_generate_fresh_typed_replay(family: str) -> None:
    cell = next(
        c for c in cells() if c.key == f"gamma.{family}.small-nearest-even-sampled-classification"
    )
    tasks = [generate_requested(cell.request, i) for i in (0, 1)]
    records = [json.loads(t.recipe_json) for t in tasks]
    assert records[0]["recipe"] != records[1]["recipe"]
    for task, record in zip(tasks, records, strict=True):
        graph = p.recipe_from_dict(record["recipe"])
        assert isinstance(graph, p.GammaConvertedGraph)
        assert len(task.feature_schema[0].vocabulary) == graph.cardinalities[0].count
        assert len(task.classes) == graph.cardinalities[-1].count
        replay = p.generate_task(graph, seed=30, task_id=record["task_id"])
        torch.testing.assert_close(task.inputs, replay.inputs, rtol=0, atol=0)
        torch.testing.assert_close(task.targets, replay.targets, rtol=0, atol=0)
        torch.testing.assert_close(task.scores, replay.scores, rtol=0, atol=0)


@pytest.mark.parametrize("family", ["softmax_disc", "prototype-student_t-laplace"])
def test_gamma_guarded_shard_resume(family: str, tmp_path: Path) -> None:
    cell = next(c for c in cells() if c.key == f"gamma.{family}.broad-ceil-sampled-classification")
    plan = g.CoveragePlan((cell,), total=2, shard_size=2)
    first = g.run_coverage_shard(plan, 0, tmp_path)
    assert first.returncode == 0, first.stderr
    assert first.summary is not None
    assert first.summary["generated"] == 2
    archives = {
        str(path): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in tmp_path.rglob("data-*.zip")
    }
    assert archives
    for path in archives:
        g.verify_group(Path(path))
    second = g.run_coverage_shard(plan, 0, tmp_path)
    assert second.returncode == 0, second.stderr
    assert second.summary is not None
    assert second.summary["generated"] == 0
    assert {
        str(path): hashlib.sha256(Path(path).read_bytes()).hexdigest() for path in archives
    } == archives
