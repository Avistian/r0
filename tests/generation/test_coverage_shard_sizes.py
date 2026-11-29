"""Per-cell execution geometry preserves quotas and source identity intervals."""

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from r0.modules import generation as g
from r0.modules import priors as p


def base(total: int = 12) -> g.CoveragePlan:
    request = g.RunRequest(
        p.LinearRecipe(rows=16, context_rows=8, features=2, signal_features=2, active_features=2),
        seed=30,
        count=1,
        sampling=g.RecipeSampling("polynomial"),
        max_seconds=60,
        max_bytes=8000000,
    )
    return g.CoveragePlan(
        (
            g.CoverageStratum("a", request, weight=3, minimum=2),
            g.CoverageStratum("b", request, weight=1, minimum=1),
            g.CoverageStratum("rare", request, weight=0, minimum=2),
        ),
        total=total,
        start=101,
        shard_size=3,
    )


def test_per_cell_sizes_preserve_exact_quotas_and_partition() -> None:
    old = base()
    plan = replace(old, version="coverage-plan-v3", shard_sizes=(("rare", 1), ("a", 2)))
    allocations = g.coverage_allocations(plan)
    assert [(a.key, a.start, a.count) for a in allocations] == [
        (a.key, a.start, a.count) for a in g.coverage_allocations(old)
    ]
    assert [a.shards for a in allocations] == [4, 1, 2]
    shards = [g.coverage_shard(plan, i) for i in range(7)]
    assert [s.request.count for s in shards] == [2, 2, 2, 1, 3, 1, 1]
    assert [
        i for s in shards for i in range(s.request.start, s.request.start + s.request.count)
    ] == list(range(101, 113))
    reopened = g.coverage_plan_from_json(plan.to_json())
    assert reopened.to_json() == plan.to_json()
    assert replace(plan, shard_sizes=tuple(reversed(plan.shard_sizes))).identity == plan.identity
    assert [row["tasks_per_shard"] for row in g.planned_coverage(plan)["shard_limits"]] == [2, 3, 1]
    assert "shard_limits" not in g.planned_coverage(old)
    assert plan.identity != old.identity
    assert "shard_sizes" not in json.loads(old.to_json())
    assert g.coverage_plan_from_json(old.to_json()) == old


@pytest.mark.parametrize(
    "sizes",
    [
        (("missing", 1),),
        (("a", 0),),
        (("a", True),),
        (("a", 1000001),),
        (("a", 2), ("a", 3)),
        ["a", 2],
    ],
)
def test_invalid_overrides_reject(sizes: Any) -> None:
    with pytest.raises(ValueError, match="shard"):
        replace(base(), version="coverage-plan-v3", shard_sizes=sizes)
    with pytest.raises(ValueError, match="shard|plan"):
        replace(base(), shard_sizes=(("a", 1),))


def test_100m_last_shard_is_lazy_and_complete() -> None:
    plan = replace(
        base(100_000_000), version="coverage-plan-v3", shard_sizes=(("a", 10000), ("rare", 1))
    )
    allocations = g.coverage_allocations(plan)
    assert sum(a.count for a in allocations) == 100_000_000
    last = g.coverage_shard(plan, sum(a.shards for a in allocations) - 1)
    assert last.request.start + last.request.count == 100_000_101
    assert len(plan.to_json()) < 10000


def test_guarded_shard_persists_and_resumes(tmp_path: Path) -> None:
    plan = replace(base(), version="coverage-plan-v3", shard_sizes=(("a", 1),))
    first = g.run_coverage_shard(plan, 0, tmp_path)
    assert first.returncode == 0, first.stderr
    assert first.summary is not None
    assert first.summary["completed"] == 1
    resumed = g.run_coverage_shard(plan, 0, tmp_path)
    assert resumed.returncode == 0, resumed.stderr
    assert resumed.summary is not None
    assert resumed.summary["generated"] == 0
    with pytest.raises(ValueError, match="shard|plan"):
        g.run_coverage_shard(replace(plan, shard_sizes=(("a", 2),)), 0, tmp_path)
