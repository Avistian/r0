"""Categorical exhaustion binds the retained source and the exact outer choice."""

import hashlib
import json
import subprocess
import sys
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import pytest

from r0.modules import generation as g
from r0.modules import priors as p
from r0.modules.generation.lib.categorical_source import select_categorical_request
from r0.modules.generation.lib.failure_evidence import (
    i2_evidence_request,
    verify_failure_evidence,
    write_failure_evidence,
)
from r0.modules.generation.lib.requests import generate_requested
from r0.modules.priors.lib.i2_exhaustion import I2ProposalExhaustedError


def component() -> g.RunRequest:
    base = g.load_request(Path("configs/generation/i2-proposed-geometry-cpu.json"))
    assert base.construction is not None
    raw = json.loads(base.construction.controls_json)
    raw["request"]["proposals"].update(min_nodes=2, max_nodes=2, offset=-1e100, proposal_limit=2)
    raw["request"]["geometry"]["topology"].update(nodes=2, offset=-1e100)
    return replace(
        base,
        count=1,
        start=0,
        construction=replace(base.construction, controls_json=json.dumps(raw)),
    )


def request(*, mixed: bool = False, weight: int = 1) -> g.RunRequest:
    inner = component()
    sources = (("i2", weight, inner),)
    if mixed:
        sources += (
            (
                "linear",
                1,
                g.RunRequest(
                    p.LinearRecipe(rows=16, context_rows=8),
                    seed=0,
                    count=1,
                    max_seconds=60,
                    max_bytes=16 * 1024**2,
                ),
            ),
        )
    outer = g.categorical_source_request(
        sources,
        seed=inner.seed,
        selector_seed=37,
        count=1,
        start=2,
        causal_limits=inner.causal_limits,
        require_fresh=not mixed,
    )
    if mixed and weight:
        assert outer.construction is not None
        construction = outer.construction
        for selector_seed in range(100):
            outer = replace(outer, construction=replace(construction, seed=selector_seed))
            if select_categorical_request(outer, 2)[1]["selected"] == "i2":
                break
        assert select_categorical_request(outer, 2)[1]["selected"] == "i2"
    return outer


@pytest.mark.parametrize("mixed", [False, True])
def test_cli_nested_exhaustion_resume_and_saved_selection(tmp_path: Path, mixed: bool) -> None:
    run = request(mixed=mixed)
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
    assert json.loads(first.stdout)["failed"] == 1
    log = next(out.rglob("failures-*.jsonl"))
    event = json.loads(log.read_text())
    payload = json.loads(log.with_name(event["evidence"]["path"]).read_text())
    assert payload["version"] == "categorical-i2-exhausted-candidate-evidence-v1"
    assert payload["outer_selection"] == json.loads(
        json.dumps(select_categorical_request(run, run.start)[1])
    )
    assert payload["outer_selection"]["selected"] == "i2"
    assert len(payload["recipe"]["proposals"]["proposals"]) == 2
    recipe = verify_failure_evidence(event, log, run)
    assert recipe is not None
    assert recipe.exhausted
    assert recipe.graph is None
    before = {p.relative_to(out): p.read_bytes() for p in out.rglob("*") if p.is_file()}
    second = subprocess.run(command, capture_output=True, text=True, timeout=45)
    assert second.returncode == 1, second.stderr
    assert json.loads(second.stdout)["attempted"] == 0
    assert before == {p.relative_to(out): p.read_bytes() for p in out.rglob("*") if p.is_file()}
    sidecar = log.with_name(event["evidence"]["path"])
    original_data, original_log = sidecar.read_bytes(), log.read_bytes()
    payload["outer_selection"]["selected"] = "swapped"
    changed = json.dumps(payload).encode()
    sidecar.write_bytes(changed)
    event["evidence"].update(sha256=hashlib.sha256(changed).hexdigest(), size_bytes=len(changed))
    log.write_text(json.dumps(event) + "\n")
    with pytest.raises(ValueError, match="source identity"):
        g.run_generation(run, out)
    sidecar.write_bytes(original_data)
    log.write_bytes(original_log)
    sidecar.unlink()
    with pytest.raises(ValueError, match="absent|changed"):
        g.run_generation(run, out)


def test_inspection_rejects_rehashed_selection_and_recipe_tampering(tmp_path: Path) -> None:
    run = request(mixed=True)
    plan = g.CoveragePlan(
        (g.CoverageStratum("mixed", replace(run, start=0)),),
        total=1,
        start=run.start,
        require_fresh=False,
    )
    result = g.run_coverage_shard(plan, 0, tmp_path)
    assert result.summary is not None
    assert result.summary["failed"] == 1
    assert g.inspect_coverage(plan, tmp_path)["totals"]["failed_unresolved"] == 1
    log = next(tmp_path.rglob("failures-*.jsonl"))
    original_event = json.loads(log.read_text())
    sidecar = log.with_name(original_event["evidence"]["path"])
    original = sidecar.read_bytes()
    mutations: tuple[tuple[str, Any], ...] = (
        ("selected", "linear"),
        ("ticket", -1),
        ("policy_id", "0" * 64),
        ("seed", True),
        ("recipe", "fabricated"),
    )
    for key, value in mutations:
        payload = json.loads(original)
        if key == "recipe":
            payload["recipe"]["proposals"]["proposals"][0]["reason"] = value
        else:
            payload["outer_selection"][key] = value
        encoded = json.dumps(payload).encode()
        sidecar.write_bytes(encoded)
        event = json.loads(json.dumps(original_event))
        event["evidence"].update(
            sha256=hashlib.sha256(encoded).hexdigest(), size_bytes=len(encoded)
        )
        log.write_text(json.dumps(event) + "\n")
        with pytest.raises(ValueError, match="source identity"):
            g.inspect_coverage(plan, tmp_path)
    sidecar.write_bytes(original)
    log.write_text(json.dumps(original_event) + "\n")
    assert run.construction is not None
    changed = replace(run, construction=replace(run.construction, seed=run.construction.seed + 1))
    with pytest.raises(ValueError, match="source identity"):
        verify_failure_evidence(original_event, log, changed)
    raw = json.loads(run.construction.controls_json)
    raw["components"][0]["weight"] += 1
    changed = replace(run, construction=replace(run.construction, controls_json=json.dumps(raw)))
    with pytest.raises(ValueError, match="source identity"):
        verify_failure_evidence(original_event, log, changed)


def test_positive_weight_reserves_and_low_storage_stays_pending(tmp_path: Path) -> None:
    assert i2_evidence_request(request(mixed=True))
    zero = request(mixed=True, weight=0)
    assert not i2_evidence_request(zero)
    assert select_categorical_request(zero, zero.start)[1]["selected"] == "linear"
    assert generate_requested(zero, zero.start).inputs.shape[0] == 16
    run = replace(request(), max_bytes=65_536)
    (tmp_path / "existing-storage.bin").write_bytes(b"x" * 35_000)
    result = g.run_generation(run, tmp_path)
    assert result.status == "STORAGE_LIMIT"
    assert (result.completed, result.failed, result.pending) == (0, 0, 1)
    assert not list(tmp_path.rglob("failures-*.jsonl"))
    assert not list(tmp_path.rglob("*-i2.json"))


def test_direct_payload_bytes_remain_v1_and_zero_weight_cannot_bind_error(tmp_path: Path) -> None:
    direct = replace(component(), start=2)
    with pytest.raises(I2ProposalExhaustedError) as caught:
        generate_requested(direct, 2)
    log = tmp_path / "failures.jsonl"
    reference = write_failure_evidence(
        caught.value, log, direct, task_id=2, max_bytes=direct.max_bytes
    )
    assert reference is not None
    expected = {
        "version": "i2-exhausted-candidate-evidence-v1",
        "recipe": asdict(caught.value.recipe),
        "seed": direct.seed,
        "task_id": 2,
    }
    assert (
        log.with_name(reference["path"]).read_bytes()
        == json.dumps(expected, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    )
    zero = request(mixed=True, weight=0)
    with pytest.raises(ValueError, match="source identity"):
        write_failure_evidence(
            caught.value, tmp_path / "other.jsonl", zero, task_id=2, max_bytes=zero.max_bytes
        )
