"""Finite persisted-pilot accounting uses real local archive/request validation."""

from dataclasses import replace
from pathlib import Path

import pytest

from r0.modules import generation as g
from r0.modules import priors as p


def saved(tmp_path: Path) -> g.CoveragePlan:
    request = g.RunRequest(
        p.LinearRecipe(rows=16, context_rows=8, features=2, signal_features=2, active_features=2),
        seed=88,
        count=1,
        max_seconds=30,
        max_bytes=8000000,
    )
    plan = g.CoveragePlan(
        (g.CoverageStratum("linear", request, tags=(("family", "linear"),)),),
        total=2,
        require_fresh=False,
    )
    (tmp_path / "coverage-plan.json").write_text(plan.to_json())
    reference = p.generate_task(request.recipe, seed=88, task_id=0)

    def produce(task_id: int) -> p.TrainingTask:
        task = p.generate_task(request.recipe, seed=88, task_id=task_id)
        return replace(
            task,
            inputs=reference.inputs,
            targets=reference.targets,
            context_indices=reference.context_indices,
            query_indices=reference.query_indices,
            feature_schema=(p.TrainingFeature("continuous"),) * 2,
        )

    g.run_generation(
        g.coverage_shard(plan, 0).request, tmp_path / "shards" / "00000000", produce=produce
    )
    return plan


def test_saved_pilot_binds_coverage_and_joint_properties(tmp_path: Path) -> None:
    plan = saved(tmp_path)
    report = g.inspect_coverage_pilot(plan, tmp_path, (0,))
    assert report["tasks"] == 2
    assert report["coverage"][0]["committed"] == 2
    assert report["agreement"]["measured_pairs"] == 1
    assert report["near_duplicates"]["exact_duplicate_pairs"] == 1
    assert report["joint_cells"][0]["tasks"] == 2
    assert report["joint_cells"][0]["tags"] == {"family": "linear"}
    assert report["joint_cells"][0]["observed"]["query_rows"] == 8
    assert report["queued"] == report["consumed"] == "NOT_MEASURED"
    assert report["generation_phase_costs"] == "NOT_MEASURED"


def test_pilot_refuses_limits_and_duplicate_shards(tmp_path: Path) -> None:
    plan = saved(tmp_path)
    with pytest.raises(ValueError, match="task limit"):
        g.inspect_coverage_pilot(plan, tmp_path, (0,), max_tasks=1)
    with pytest.raises(ValueError, match="byte limit"):
        g.inspect_coverage_pilot(plan, tmp_path, (0,), max_bytes=1)
    with pytest.raises(ValueError, match="unique"):
        g.inspect_coverage_pilot(plan, tmp_path, (0, 0))


def test_pilot_rejects_active_writer_and_changed_manifest(tmp_path: Path) -> None:
    import fcntl

    plan = saved(tmp_path)
    with (tmp_path / "shards/00000000/.writer.lock").open("r") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(ValueError, match="actively written"):
            g.inspect_coverage_pilot(plan, tmp_path, (0,))
    (tmp_path / "coverage-plan.json").write_text(replace(plan, total=3).to_json())
    with pytest.raises(ValueError, match="different plan"):
        g.inspect_coverage_pilot(plan, tmp_path, (0,))


def test_missing_shard_remains_pending_not_zero_requested(tmp_path: Path) -> None:
    plan = saved(tmp_path)
    report = g.inspect_coverage_pilot(plan, tmp_path / "absent", (0,))
    assert report["tasks"] == 0
    assert report["coverage"][0]["requested"] == report["coverage"][0]["pending"] == 2
    assert report["agreement"]["eligible_pairs"] == 0
    assert report["joint_cells"] == []


def test_shard_created_after_missing_snapshot_stays_pending(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import shutil

    source = tmp_path / "source"
    source.mkdir()
    plan = saved(source)
    target = tmp_path / "target"
    target.mkdir()
    shutil.copyfile(source / "coverage-plan.json", target / "coverage-plan.json")
    root = target / "shards/00000000"
    original_exists = Path.exists
    created = False

    def concurrent_create(path: Path) -> bool:
        nonlocal created
        if path == root and not created:
            created = True
            shutil.copytree(source / "shards", target / "shards")
            return False
        return original_exists(path)

    monkeypatch.setattr(Path, "exists", concurrent_create)
    report = g.inspect_coverage_pilot(plan, target, (0,), max_bytes=1)
    assert created
    assert report["tasks"] == 0
    assert report["coverage"][0]["pending"] == 2
