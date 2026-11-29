"""Literal equal-compute examples, hierarchical shares and retained estimate custody."""

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from r0.modules import generation as g
from r0.modules import priors as p
from r0.modules.generation.lib.cost_allocation import (
    GenerationCostEstimate,
    allocate_cost_aware,
    cost_allocation_from_json,
)


def template(total: int = 14) -> g.CoveragePlan:
    request = g.RunRequest(
        p.LinearRecipe(rows=16, context_rows=8, features=1, signal_features=1, active_features=1),
        seed=57,
        count=1,
        group_size=1,
        max_seconds=30,
        max_bytes=8_000_000,
        sampling=g.RecipeSampling("polynomial"),
    )
    return g.CoveragePlan(
        tuple(g.CoverageStratum(k, request, minimum=1) for k in ("cheap", "expensive")), total
    )


def estimates():
    return (
        GenerationCostEstimate("cheap", 1, "authored example"),
        GenerationCostEstimate("expensive", 3, "authored example"),
    )


def test_equal_compute_with_task_floors_and_exact_replay() -> None:
    result = allocate_cost_aware(template(), estimates())
    # Twelve residual tasks: nine cost 1, three cost 3. Floors cost 4 more.
    assert [s.minimum for s in result.plan.strata] == [10, 4]
    assert result.estimated_microseconds == 22
    assert result.residual_probabilities == (("cheap", "3/4"), ("expensive", "1/4"))
    assert cost_allocation_from_json(result.to_json()) == result
    assert allocate_cost_aware(template(), tuple(reversed(estimates()))) == result
    for key in ("estimated_microseconds", "plan", "residual_probabilities", "actual_compute"):
        raw = json.loads(result.to_json())
        raw[key] = None
        with pytest.raises(ValueError, match="replay"):
            cost_allocation_from_json(json.dumps(raw))


def test_estimate_cap_never_discards_coverage_floor() -> None:
    assert allocate_cost_aware(template(), estimates(), estimate_limit_microseconds=22)
    with pytest.raises(ValueError, match="exceeds estimate limit"):
        allocate_cost_aware(template(), estimates(), estimate_limit_microseconds=21)
    all_floors = replace(template(2), strata=tuple(replace(s, weight=0) for s in template().strata))
    assert allocate_cost_aware(all_floors, estimates()).estimated_microseconds == 4


def test_hierarchical_weights_are_compute_shares_not_task_shares() -> None:
    base = template()
    strata = tuple(
        replace(s, tags=(("family", s.key),), weight=9 if s.key == "cheap" else 1)
        for s in base.strata
    )
    plan = replace(
        base,
        strata=strata,
        hierarchy=g.CoverageHierarchy(("family",), ((("expensive",), 3),)),
        version="coverage-plan-v2",
    )
    # Branch compute shares 1:3 cancel costs 1:3. Single-leaf weight 9
    # cannot steal mass from the other branch.
    result = allocate_cost_aware(plan, estimates())
    assert [s.minimum for s in result.plan.strata] == [7, 7]
    assert result.estimated_microseconds == 28
    assert result.plan.hierarchy is None
    assert result.template.hierarchy == plan.hierarchy
    assert cost_allocation_from_json(result.to_json()) == result


def test_zero_residual_share_preserves_floor_and_100m_total() -> None:
    plan = template(100_000_000)
    plan = replace(plan, strata=(plan.strata[0], replace(plan.strata[1], weight=0)))
    result = allocate_cost_aware(plan, estimates())
    assert [s.minimum for s in result.plan.strata] == [99_999_999, 1]
    assert sum(a.count for a in g.coverage_allocations(result.plan)) == 100_000_000


def test_tie_break_and_identity_changes_with_estimate_provenance() -> None:
    costs = (estimates()[0], replace(estimates()[1], microseconds=1))
    result = allocate_cost_aware(template(3), costs)
    assert [s.minimum for s in result.plan.strata] == [2, 1]
    changed = allocate_cost_aware(
        template(3), (replace(costs[0], evidence="other report"), costs[1])
    )
    assert changed.plan == result.plan
    assert changed.identity != result.identity


@pytest.mark.parametrize("value", [0, -1, True, 1.5, float("nan"), 10**16])
def test_invalid_costs(value: Any) -> None:
    with pytest.raises(ValueError, match="cost estimate"):
        GenerationCostEstimate("cheap", value, "example")


def test_missing_and_duplicate_estimates_rejected() -> None:
    for invalid in (estimates()[:1], (estimates()[0], estimates()[0])):
        with pytest.raises(ValueError, match="every stratum"):
            allocate_cost_aware(template(), invalid)


def test_saved_cost_policy_resume_and_changed_evidence_rejected(tmp_path: Path) -> None:
    result = allocate_cost_aware(template(2), estimates())
    first = g.run_cost_aware_shard(result, 0, tmp_path)
    assert first.returncode == 0
    paths = sorted(tmp_path.rglob("*.zip"))
    assert paths
    before = {path: path.read_bytes() for path in paths}
    again = g.run_cost_aware_shard(result, 0, tmp_path)
    assert again.returncode == 0
    assert again.summary is not None
    assert again.summary["generated"] == 0
    assert {path: path.read_bytes() for path in paths} == before
    assert g.load_cost_allocation(tmp_path / "cost-allocation.json") == result
    assert g.inspect_cost_allocation(result, tmp_path)["actual_compute"] == "NOT_MEASURED"
    changed = allocate_cost_aware(
        template(2), (replace(estimates()[0], evidence="changed assumption"), estimates()[1])
    )
    with pytest.raises(ValueError, match="different cost allocation receipt"):
        g.run_cost_aware_shard(changed, 0, tmp_path)
