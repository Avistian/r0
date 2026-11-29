"""Real exhausted proposals survive CLI, resume and source-bound inspection."""

import hashlib
import json
import subprocess
import sys
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import pytest

from r0.modules import generation as g
from r0.modules.generation.lib.failure_evidence import verify_failure_evidence
from r0.modules.generation.lib.failures import failure_bucket
from r0.modules.generation.lib.requests import generate_requested
from r0.modules.priors.lib.i2_exhaustion import I2ProposalExhaustedError


def request() -> g.RunRequest:
    base = g.load_request(Path("configs/generation/i2-proposed-geometry-cpu.json"))
    assert base.construction is not None
    controls = json.loads(base.construction.controls_json)
    controls["request"]["proposals"].update(
        min_nodes=2, max_nodes=2, offset=-1e100, proposal_limit=2
    )
    controls["request"]["geometry"]["topology"].update(nodes=2, offset=-1e100)
    return replace(
        base,
        count=1,
        start=2,
        construction=replace(base.construction, controls_json=json.dumps(controls)),
    )


def test_typed_exhaustion_keeps_all_proposals_without_fitting(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import r0.modules.priors.lib.geometry_graph_sampling as geometry

    def forbidden(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("exhausted candidate must not fit a mechanism")

    monkeypatch.setattr(geometry, "materialize_geometry_tail", forbidden)
    import r0.modules.priors.lib.i2_geometry as i2

    monkeypatch.setattr(i2, "materialize_geometry_tail", forbidden)
    run = request()
    with pytest.raises(I2ProposalExhaustedError, match="exhausted after 2") as caught:
        generate_requested(run, 2)
    error = caught.value
    assert error.seed == run.seed
    assert error.task_id == 2
    assert error.recipe.exhausted
    assert error.recipe.graph is None
    assert len(error.recipe.proposals.proposals) == 2
    assert error.recipe.initial[2:] == error.recipe.final[2:]
    assert len(str(error)) < 100


def test_real_cli_exhaustion_and_resume_retains_identical_evidence(tmp_path: Path) -> None:
    run = request()
    config, out = tmp_path / "request.json", tmp_path / "out"
    config.write_text(json.dumps(asdict(run)))
    command = [
        sys.executable,
        "-c",
        "from r0.cli import main; main()",
        "generate",
        "--config",
        str(config),
        "--out",
        str(out),
    ]
    first = subprocess.run(command, capture_output=True, text=True, timeout=45)
    assert first.returncode == 1, first.stderr
    summary = json.loads(first.stdout)
    assert (summary["completed"], summary["failed"], summary["pending"]) == (0, 1, 0)
    log = next(out.rglob("failures-*.jsonl"))
    event = json.loads(log.read_text())
    assert failure_bucket(event) == "source-generation:proposal-exhausted"
    recipe = verify_failure_evidence(event, log, run)
    assert recipe is not None
    assert recipe.exhausted
    assert len(recipe.proposals.proposals) == 2
    assert recipe.graph is None
    assert recipe.initial[2:] == recipe.final[2:]
    assert not list(out.rglob("data-*.json"))
    before = {p.relative_to(out).as_posix(): p.read_bytes() for p in out.rglob("*") if p.is_file()}
    second = subprocess.run(command, capture_output=True, text=True, timeout=45)
    assert second.returncode == 1
    assert json.loads(second.stdout)["attempted"] == 0
    assert before == {
        p.relative_to(out).as_posix(): p.read_bytes() for p in out.rglob("*") if p.is_file()
    }
    sidecar = log.with_name(event["evidence"]["path"])
    original = sidecar.read_bytes()
    sidecar.write_bytes(
        original.replace(b'"exhausted"', b'"tampered!"', 1)
        if b'"exhausted"' in original
        else original + b" "
    )
    with pytest.raises(ValueError, match="changed|checksum"):
        verify_failure_evidence(event, log, run)
    with pytest.raises(ValueError, match="changed|checksum"):
        g.run_generation(run, out)
    sidecar.write_bytes(original)
    event_bytes = log.read_bytes()
    log.unlink()
    with pytest.raises(ValueError, match="no retained failure event"):
        g.run_generation(run, out)
    log.write_bytes(event_bytes)


def test_inspector_rejects_tampered_custody_even_with_rehashed_sidecar(tmp_path: Path) -> None:
    run = request()
    plan = g.CoveragePlan((g.CoverageStratum("i2", replace(run, start=0)),), total=1, start=2)
    result = g.run_coverage_shard(plan, 0, tmp_path)
    assert result.summary is not None
    assert result.summary["failed"] == 1
    report = g.inspect_coverage(plan, tmp_path)
    assert report["totals"]["committed"] == 0
    assert report["totals"]["failed_unresolved"] == 1
    log = next(tmp_path.rglob("failures-*.jsonl"))
    event = json.loads(log.read_text())
    sidecar = log.with_name(event["evidence"]["path"])
    original_log, original_data = log.read_bytes(), sidecar.read_bytes()
    data = json.loads(original_data)
    data["recipe"]["proposals"]["proposals"][0]["reason"] = "fabricated"
    encoded = json.dumps(data).encode()
    sidecar.write_bytes(encoded)
    event["evidence"].update(sha256=hashlib.sha256(encoded).hexdigest(), size_bytes=len(encoded))
    log.write_text(json.dumps(event) + "\n")
    with pytest.raises(ValueError, match="source identity"):
        g.inspect_coverage(plan, tmp_path)
    sidecar.write_bytes(original_data)
    log.write_bytes(original_log)
    event = json.loads(original_log)
    event.pop("evidence")
    with pytest.raises(ValueError, match="missing"):
        verify_failure_evidence(event, log, run)
    event = json.loads(original_log)
    event["evidence"]["path"] = "../outside.json"
    with pytest.raises(ValueError, match="reference"):
        verify_failure_evidence(event, log, run)


def test_insufficient_evidence_budget_stays_pending_and_larger_budget_works(tmp_path: Path) -> None:
    small = replace(request(), max_bytes=65_536)
    (tmp_path / "small").mkdir()
    (tmp_path / "small" / "existing-storage.bin").write_bytes(b"x" * 35_000)
    result = g.run_generation(small, tmp_path / "small")
    assert result.status == "STORAGE_LIMIT"
    assert (result.completed, result.failed, result.pending) == (0, 0, 1)
    assert not list((tmp_path / "small").rglob("failures-*.jsonl"))
    assert not list((tmp_path / "small").rglob("*-i2.json"))
    assert (
        sum(p.stat().st_size for p in (tmp_path / "small").rglob("*") if p.is_file())
        <= small.max_bytes
    )
    large = g.run_generation(request(), tmp_path / "large")
    assert (large.completed, large.failed, large.pending) == (0, 1, 0)


def test_legacy_failure_bytes_unchanged(tmp_path: Path) -> None:
    from r0.modules import priors as p

    run = g.RunRequest(
        p.LinearRecipe(rows=16, context_rows=4),
        seed=0,
        count=1,
        max_seconds=10,
        max_bytes=1_000_000,
    )

    def fail(task_id: int) -> p.TrainingTask:
        raise ValueError("old failure")

    result = g.run_generation(run, tmp_path, produce=fail)
    assert result.failed == 1
    log = next(tmp_path.rglob("failures-*.jsonl"))
    assert (
        log.read_text()
        == json.dumps(
            {
                "task_id": 0,
                "error": "ValueError: old failure",
                "failure_version": "generation-failure-v2",
                "stage": "producer",
                "reason": "unclassified",
                "exception_type": "ValueError",
            }
        )
        + "\n"
    )
    assert verify_failure_evidence(json.loads(log.read_text()), log, run) is None
