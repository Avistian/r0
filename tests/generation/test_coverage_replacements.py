"""Failed IDs remain immutable while bounded replacement rounds retain exact quotas."""

import json
from dataclasses import replace
from pathlib import Path

import pytest

from r0.modules import generation as g
from r0.modules import priors as p
from r0.modules.generation.lib.coverage_lock import coverage_writer
from r0.modules.generation.lib.requests import generate_requested


def plan() -> g.CoveragePlan:
    request = g.RunRequest(
        p.TabForestRecipe(
            rows=16,
            context_rows=8,
            min_features=3,
            max_features=3,
            base_size=32,
            categorical_x=False,
            max_classes=3,
        ),
        seed=5,
        count=1,
        max_seconds=30,
        max_bytes=8000000,
    )
    return g.CoveragePlan(
        (
            g.CoverageStratum("a", request, minimum=2, tags=(("family", "tree"),)),
            g.CoverageStratum("b", request, minimum=2, tags=(("family", "tree"),)),
        ),
        total=4,
        shard_size=2,
        start=10,
        version="coverage-plan-v2",
        hierarchy=g.CoverageHierarchy(("family",)),
    )


def run_fixture(campaign: g.CoveragePlan, out: Path, failures: set[int]) -> None:
    out.mkdir()
    (out / "coverage-plan.json").write_text(campaign.to_json())
    for allocation in g.coverage_allocations(campaign):
        shard = g.coverage_shard(campaign, allocation.first_shard)

        def produce(task_id: int, request: g.RunRequest = shard.request) -> p.TrainingTask:
            if task_id in failures:
                raise ValueError("deliberate fixture rejection")
            return generate_requested(request, task_id)

        g.run_generation(shard.request, out / "shards" / f"{shard.index:08d}", produce=produce)


@pytest.mark.parametrize("version", ["coverage-plan-v2", "coverage-plan-v3"])
def test_seal_and_replacement_preserve_cells_and_do_not_reuse_failed_ids(
    tmp_path: Path, version: str
) -> None:
    original = replace(
        plan(),
        version=version,
        shard_sizes=(("a", 2), ("b", 2)) if version == "coverage-plan-v3" else (),
    )
    out = tmp_path / "first"
    run_fixture(original, out, {10, 13})
    failures = {p: p.read_bytes() for p in out.rglob("failures-*.jsonl")}
    seal = g.seal_coverage(original, out)
    assert seal["report"]["totals"]["committed"] == 2
    assert seal["report"]["totals"]["failed_unresolved"] == 2
    assert g.seal_coverage(original, out) == seal
    with pytest.raises(ValueError, match="proposal budget"):
        g.replacement_coverage(original, out, max_proposals=1)
    inherited = g.replacement_coverage(original, out, max_proposals=2)
    assert inherited is not None
    assert inherited.shard_sizes == original.shard_sizes
    replacement = g.replacement_coverage(original, out, max_proposals=2, shard_size=1)
    assert replacement is not None
    assert replacement.shard_sizes == ()
    assert replacement == g.replacement_coverage(original, out, max_proposals=2, shard_size=1)
    assert replacement.start == 14
    assert replacement.total == 2
    assert {a.key: a.count for a in g.coverage_allocations(replacement)} == {"a": 1, "b": 1}
    assert [s.request for s in replacement.strata] == [s.request for s in original.strata]
    assert all(dict(s.tags)["replacement-parent"] == original.identity for s in replacement.strata)
    assert g.coverage_plan_from_json(replacement.to_json()) == replacement
    with pytest.raises(ValueError, match="sealed"):
        g.run_coverage_shard(original, 0, out, retry_failed=True)
    assert failures == {p: p.read_bytes() for p in out.rglob("failures-*.jsonl")}
    next_out = tmp_path / "replacement"
    for index in (0, 1):
        result = g.run_coverage_shard(replacement, index, next_out)
        assert result.returncode == 0, result.stderr
    assert g.inspect_coverage(replacement, next_out)["totals"]["committed"] == 2
    g.seal_coverage(replacement, next_out)
    assert g.replacement_coverage(replacement, next_out, max_proposals=2) is None


def test_repeated_rejection_keeps_chain_and_zero_deficit_cells(tmp_path: Path) -> None:
    original = plan()
    out = tmp_path / "first"
    run_fixture(original, out, {10})
    g.seal_coverage(original, out)
    second = g.replacement_coverage(original, out, max_proposals=1)
    assert second is not None
    assert {a.key: a.count for a in g.coverage_allocations(second)} == {"a": 1, "b": 0}
    next_out = tmp_path / "next"
    # Only the nonempty allocation is an executable shard.
    next_out.mkdir()
    (next_out / "coverage-plan.json").write_text(second.to_json())
    shard = g.coverage_shard(second, 0)

    def reject(task_id: int) -> p.TrainingTask:
        raise ValueError("second-round fixture rejection")

    g.run_generation(shard.request, next_out / "shards" / "00000000", produce=reject)
    g.seal_coverage(second, next_out)
    third = g.replacement_coverage(second, next_out, max_proposals=1)
    assert third is not None
    assert third.start == 15
    assert third.total == 1
    assert all(dict(s.tags)["replacement-parent"] == second.identity for s in third.strata)
    assert third.strata[0].request == original.strata[0].request


def test_seal_refuses_pending_or_active_writers(tmp_path: Path) -> None:
    original = plan()
    # Multiple shard writers can hold shared leases concurrently.
    with (
        coverage_writer(tmp_path, original.to_json()),
        coverage_writer(tmp_path, original.to_json()),
        pytest.raises(ValueError, match="writer is active"),
    ):
        g.seal_coverage(original, tmp_path)
    with pytest.raises(ValueError, match="terminal outcomes"):
        g.seal_coverage(original, tmp_path)
    assert not (tmp_path / "coverage-seal.json").exists()
    with pytest.raises(ValueError, match="sealed coverage"):
        g.replacement_coverage(original, tmp_path, max_proposals=4)


def test_seal_detects_same_count_failure_text_tampering(tmp_path: Path) -> None:
    original = plan()
    out = tmp_path / "first"
    run_fixture(original, out, {10})
    g.seal_coverage(original, out)
    failure = next(out.rglob("failures-*.jsonl"))
    data = json.loads(failure.read_text())
    data["error"] = "changed error but identical outcome counts"
    failure.write_text(json.dumps(data) + "\n")
    with pytest.raises(ValueError, match="contents changed"):
        g.replacement_coverage(original, out, max_proposals=1)


def test_successful_seal_needs_no_replacements_and_rejects_wrong_plan(tmp_path: Path) -> None:
    original = plan()
    out = tmp_path / "first"
    run_fixture(original, out, set())
    g.seal_coverage(original, out)
    assert g.replacement_coverage(original, out, max_proposals=1) is None
    with pytest.raises(ValueError, match="different plan"):
        g.seal_coverage(replace(original, start=20), out)
    with pytest.raises(ValueError, match="independent-source"):
        g.replacement_coverage(replace(original, require_fresh=False), out, max_proposals=1)


def test_empty_zip_without_terminal_attempt_is_still_incomplete(tmp_path: Path) -> None:
    original = plan()
    out = tmp_path / "first"
    run_fixture(original, out, {10, 11, 12, 13})
    report = g.inspect_coverage(original, out)
    assert report["totals"]["incomplete_archives"] == 0
    assert report["totals"]["failed_unresolved"] == 4
    summary = next(out.rglob("attempt-*.json"))
    original_bytes = summary.read_bytes()
    data = json.loads(original_bytes)
    data["uncommitted"] = [10]
    summary.write_text(json.dumps(data))
    assert g.inspect_coverage(original, out)["totals"]["incomplete_archives"] == 1
    with pytest.raises(ValueError, match="terminal outcomes"):
        g.seal_coverage(original, out)
    summary.write_bytes(original_bytes)
    g.seal_coverage(original, out)
    replacement = g.replacement_coverage(original, out, max_proposals=4)
    assert replacement is not None
    assert replacement.total == 4


def test_sealing_rejects_links_without_reading_target(tmp_path: Path) -> None:
    original = plan()
    out = tmp_path / "first"
    run_fixture(original, out, set())
    target = tmp_path / "unrelated"
    target.write_bytes(b"unrelated local file")
    (out / "link").symlink_to(target)
    with pytest.raises(ValueError, match="symbolic links"):
        g.seal_coverage(original, out)
    assert not (out / "coverage-seal.json").exists()


def test_campaign_lease_is_held_through_guarded_worker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from r0.modules.generation.lib import coverage

    original = plan()
    out = tmp_path / "first"
    run_fixture(original, out, set())
    real_worker = coverage.run_guarded

    def worker(
        request: g.RunRequest, directory: Path, *, workers: int, retry_failed: bool
    ) -> g.JobResult:
        with pytest.raises(ValueError, match="writer is active"):
            g.seal_coverage(original, out)
        return real_worker(request, directory, workers=workers, retry_failed=retry_failed)

    monkeypatch.setattr(coverage, "run_guarded", worker)
    result = g.run_coverage_shard(original, 0, out)
    assert result.returncode == 0
    assert result.summary is not None
    assert result.summary["generated"] == 0
    g.seal_coverage(original, out)
