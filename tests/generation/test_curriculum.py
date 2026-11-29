"""Predetermined stages preserve exact quotas, identities and restart custody."""

import json
from dataclasses import replace
from pathlib import Path

import pytest

from r0.modules import generation as g
from r0.modules import priors as p


def stage(name: str, total: int = 3):
    request = g.RunRequest(
        p.LinearRecipe(rows=16, context_rows=8, features=1, signal_features=1, active_features=1),
        seed=71,
        count=1,
        group_size=1,
        max_seconds=30,
        max_bytes=8_000_000,
        sampling=g.RecipeSampling("polynomial"),
    )
    return g.CurriculumPhase(
        name, g.CoveragePlan((g.CoverageStratum("poly", request),), total, shard_size=2)
    )


def test_phase_order_exact_global_ids_and_manifest_replay() -> None:
    plan = g.CurriculumPlan((stage("early"), stage("late", 5)), start=100)
    assert g.curriculum_plan_from_json(plan.to_json()) == plan
    report = g.planned_curriculum(plan)
    assert report["total"] == 8
    assert report["shards"] == 5
    assert [p["start"] for p in report["phases"]] == [100, 103]
    ids: list[int] = []
    for i in range(5):
        shard = g.curriculum_shard(plan, i)
        ids.extend(range(shard.request.start, shard.request.start + shard.request.count))
    assert ids == list(range(100, 108))
    assert g.curriculum_shard(plan, 2).phase_key == "late"
    assert replace(plan, phases=tuple(reversed(plan.phases))).identity != plan.identity
    with pytest.raises(ValueError, match="index"):
        g.curriculum_shard(plan, True)
    with pytest.raises(ValueError, match="outside"):
        g.curriculum_shard(plan, 5)


def test_100m_schedule_is_lazy_and_bounded() -> None:
    plan = g.CurriculumPlan((stage("early", 30_000_000), stage("late", 70_000_000)))
    last = g.curriculum_shard(plan, 49_999_999)
    assert last.request.start + last.request.count == 100_000_000
    assert len(plan.to_json()) < 20000
    with pytest.raises(ValueError, match="100 million"):
        g.CurriculumPlan((stage("early", 100_000_000), stage("late", 1)))


def test_strict_controls_and_canonical_nested_plans() -> None:
    phase = stage("early")
    with pytest.raises(ValueError, match="unique"):
        g.CurriculumPlan((phase, phase))
    with pytest.raises(ValueError, match="zero"):
        g.CurriculumPhase("bad", replace(phase.plan, start=1))
    plan = g.CurriculumPlan((phase,))
    raw = json.loads(plan.to_json())
    raw["phases"][0]["extra"] = True
    with pytest.raises(ValueError, match="fields"):
        g.curriculum_plan_from_json(json.dumps(raw))
    with pytest.raises(ValueError, match="start"):
        replace(plan, start=True)


def test_saved_stages_reopen_resume_and_refuse_changed_curriculum(tmp_path: Path) -> None:
    plan = g.CurriculumPlan((stage("early", 1), stage("late", 1)))
    # Materialization order does not claim training consumption order.
    result = g.run_curriculum_shard(plan, 1, tmp_path)
    assert result.returncode == 0, result.stderr
    report = g.inspect_curriculum(plan, tmp_path)
    assert report["totals"]["committed"] == 1
    assert report["totals"]["pending"] == 1
    assert report["training_consumption"] == "NOT_MEASURED"
    assert g.run_curriculum_shard(plan, 0, tmp_path).returncode == 0
    result = g.run_curriculum_shard(g.curriculum_plan_from_json(plan.to_json()), 1, tmp_path)
    assert result.summary is not None
    assert result.summary["generated"] == 0
    assert g.inspect_curriculum(plan, tmp_path)["totals"]["committed"] == 2
    changed = replace(plan, phases=tuple(reversed(plan.phases)))
    with pytest.raises(ValueError, match="different curriculum"):
        g.run_curriculum_shard(changed, 0, tmp_path)
    with pytest.raises(ValueError, match="different curriculum"):
        g.inspect_curriculum(changed, tmp_path)
    manifest = tmp_path / "curriculum-plan.json"
    manifest.unlink()
    with pytest.raises(ValueError, match="unbound"):
        g.run_curriculum_shard(plan, 0, tmp_path)


def test_phase_weights_change_quotas_and_preserve_zero_weight_floor() -> None:
    request = stage("template").plan.strata[0].request
    early = g.CoveragePlan(
        (
            g.CoverageStratum("a", request, weight=3, minimum=0),
            g.CoverageStratum("b", request, weight=1, minimum=0),
            g.CoverageStratum("rare", request, weight=0, minimum=1),
        ),
        total=9,
    )
    late = replace(
        early,
        strata=tuple(
            replace(s, weight=1 if s.key == "a" else 3 if s.key == "b" else 0) for s in early.strata
        ),
    )
    plan = g.CurriculumPlan((g.CurriculumPhase("early", early), g.CurriculumPhase("late", late)))
    counts = [
        [a.count for a in g.coverage_allocations(g.curriculum_phase_plan(plan, i))] for i in (0, 1)
    ]
    assert counts == [[6, 2, 1], [2, 6, 1]]


def test_failures_remain_in_original_phase_accounting(tmp_path: Path) -> None:
    plan = g.CurriculumPlan((stage("fails", 1), stage("works", 1)))
    assert g.run_curriculum_shard(plan, 1, tmp_path).returncode == 0
    phase = g.curriculum_phase_plan(plan, 0)
    root = tmp_path / "phases" / "0000"
    root.mkdir(parents=True)
    (root / "coverage-plan.json").write_text(phase.to_json())

    def broken(task_id: int) -> p.TrainingTask:
        raise ValueError(f"deliberate numeric failure {task_id}")

    result = g.run_generation(
        g.coverage_shard(phase, 0).request, root / "shards" / "00000000", produce=broken
    )
    assert result.completed == 0
    report = g.inspect_curriculum(plan, tmp_path)
    assert report["totals"]["committed"] == 1
    assert report["totals"]["failed_unresolved"] == 1
    assert report["totals"]["pending"] == 0
    assert report["phases"][0]["report"]["totals"]["failed_unresolved"] == 1
    assert report["status"] == "INCOMPLETE"
