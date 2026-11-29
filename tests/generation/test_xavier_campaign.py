"""Xavier portfolio quotas bind actual fresh networks and preserve older campaigns."""

import hashlib
import json
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from r0.modules import generation as g
from r0.modules import priors as p
from r0.modules.generation.lib.campaign_xavier import xavier_campaign_strata
from r0.modules.generation.lib.requests import generate_requested

ARCHITECTURES = (
    "dense",
    "individual-sparse",
    "block-sparse",
    "skip",
    "residual",
    "irregular",
    "gated",
)
LAWS = ("xavier-normal", "xavier-uniform")
SHAPES = ("small-context", "binary", "rare-multiclass", "wide-noisy")


def cells() -> tuple[g.CoverageStratum, ...]:
    return xavier_campaign_strata(seed=30, minimum=2, limits=None, version="test")


def test_xavier_full_cross_product_and_100m_allocation() -> None:
    previous = g.generator_campaign(
        version="generator-campaign-candidate-v6", total=744, minimum_per_stratum=2, shard_size=2
    )
    plan = g.generator_campaign(
        version="generator-campaign-candidate-v7", total=856, minimum_per_stratum=2, shard_size=2
    )
    assert len(plan.strata) == 428
    assert [s.request for s in plan.strata[:372]] == [s.request for s in previous.strata]
    assert [s.key for s in plan.strata[:372]] == [s.key for s in previous.strata]
    actual: set[tuple[str, str, str]] = set()
    for cell in plan.strata[372:]:
        assert cell.request.construction is not None
        controls = json.loads(cell.request.construction.controls_json)
        assert controls["topology"] == "per-task"
        prior = controls["source"]["network_prior"]
        assert prior["fan_in"] is False
        assert prior["weight_scale"] == 1
        actual.add((prior["families"][0], prior["weight_laws"][0], dict(cell.tags)["shape"]))
    assert actual == {(a, law, shape) for a in ARCHITECTURES for law in LAWS for shape in SHAPES}
    assert g.coverage_plan_from_json(plan.to_json()).to_json() == plan.to_json()
    large = replace(
        plan, total=100_000_000, strata=tuple(replace(s, minimum=1000) for s in plan.strata)
    )
    allocations = g.coverage_allocations(large)
    assert sum(a.count for a in allocations) == 100_000_000
    assert min(a.count for a in allocations) >= 1000


@pytest.mark.parametrize("architecture", ARCHITECTURES)
@pytest.mark.parametrize("law", LAWS)
def test_xavier_architectures_generate_fresh_replayable_functions(
    architecture: str, law: str
) -> None:
    shape = SHAPES[(ARCHITECTURES.index(architecture) + LAWS.index(law)) % len(SHAPES)]
    cell = next(c for c in cells() if c.key == f"xavier.{architecture}-{law}.{shape}")
    tasks = [generate_requested(cell.request, i) for i in (0, 1)]
    records = [json.loads(t.recipe_json) for t in tasks]
    assert records[0]["recipe"] != records[1]["recipe"]
    for task, record in zip(tasks, records, strict=True):
        replay = p.generate_task(
            p.recipe_from_dict(record["recipe"]), seed=30, task_id=record["task_id"]
        )
        torch.testing.assert_close(task.inputs, replay.inputs, rtol=0, atol=0)
        torch.testing.assert_close(task.targets, replay.targets, rtol=0, atol=0)
        torch.testing.assert_close(task.scores, replay.scores, rtol=0, atol=0)


def test_xavier_guarded_campaign_resume_preserves_archives(tmp_path: Path) -> None:
    cell = next(c for c in cells() if c.key == "xavier.gated-xavier-uniform.binary")
    plan = g.CoveragePlan((cell,), total=2, shard_size=2)
    first = g.run_coverage_shard(plan, 0, tmp_path)
    assert first.returncode == 0, first.stderr
    assert first.summary is not None
    assert first.summary["generated"] == 2
    before = {
        str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in tmp_path.rglob("data-*.zip")
    }
    assert before
    for path in before:
        g.verify_group(Path(path))
    second = g.run_coverage_shard(plan, 0, tmp_path)
    assert second.returncode == 0, second.stderr
    assert second.summary is not None
    assert second.summary["generated"] == 0
    assert {
        str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in tmp_path.rglob("data-*.zip")
    } == before
