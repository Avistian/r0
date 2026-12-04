"""Real fitted-source observation failures retain bounded, request-bound evidence."""

import hashlib
import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from sklearn.tree import DecisionTreeRegressor  # pyright: ignore[reportMissingTypeStubs]

from r0.modules import generation as g
from r0.modules import priors as p
from r0.modules.generation.lib.failure_evidence import verify_failure_evidence
from r0.modules.generation.lib.observation_failure_evidence import (
    load_observation_failure_source,
    reserves_observation_evidence,
)


def request(*, categorical: bool = False) -> g.RunRequest:
    inner = g.RunRequest(
        p.TabForestRecipe(
            rows=16,
            context_rows=8,
            min_features=2,
            max_features=2,
            max_classes=3,
            min_depth=2,
            max_depth=2,
            base_size=32,
            categorical_x=False,
        ),
        seed=31,
        count=1,
        group_size=1,
        max_seconds=30,
        max_bytes=8_000_000,
        observation=g.ObservationRequest(
            p.MissingnessPlan("mcar", (0,), probability=0),
            measurements=(
                p.MeasurementStage("affine", (0,), (("scale", 0.0), ("shift", 1000.0))),
                p.MeasurementStage("exp", (0,)),
            ),
        ),
    )
    return (
        g.categorical_source_request(
            (("fitted", 1, inner),),
            seed=31,
            count=1,
            group_size=1,
        )
        if categorical
        else inner
    )


def event_at(out: Path) -> tuple[Path, dict[str, Any]]:
    log = next(out.rglob("failures-*.jsonl"))
    return log, json.loads(log.read_text())


def forbidden(*args: object, **kwargs: object) -> Any:
    raise AssertionError("saved source must not refit or regenerate for inspection")


@pytest.mark.parametrize("categorical", [False, True])
def test_real_failure_keeps_frozen_fitted_source_and_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, categorical: bool
) -> None:
    run = request(categorical=categorical)
    assert g.run_generation(run, tmp_path).failed == 1
    log, event = event_at(tmp_path)
    assert event["stage"] == "observation"
    assert event["reason"] == "unclassified"  # Existing measurement error schema unchanged.
    assert "overflow" in event["error"] or "finite" in event["error"]
    monkeypatch.setattr(DecisionTreeRegressor, "fit", forbidden)
    source = load_observation_failure_source(event, log, run)
    realized = p.recipe_from_dict(source["recipe"])
    assert isinstance(realized, p.RealizedTabForestRecipe)
    assert realized.task_id == 0
    assert realized.seed == 31
    replay = p.generate_task(realized, seed=31, task_id=0)
    assert json.loads(replay.recipe_json)["recipe"] == source["recipe"]
    monkeypatch.setattr(p, "generate_task", forbidden)
    verify_failure_evidence(event, log, run)
    before = {f.relative_to(tmp_path): f.read_bytes() for f in tmp_path.rglob("*") if f.is_file()}
    resumed = g.run_generation(run, tmp_path)
    assert resumed.failed == 1
    assert resumed.attempted == 0
    assert before == {
        f.relative_to(tmp_path): f.read_bytes() for f in tmp_path.rglob("*") if f.is_file()
    }


@pytest.mark.parametrize("mutation", ["checksum", "source-id", "selection", "request", "missing"])
def test_changed_evidence_rejected_even_after_rehash(tmp_path: Path, mutation: str) -> None:
    run = request(categorical=True)
    g.run_generation(run, tmp_path)
    log, event = event_at(tmp_path)
    ref = event["evidence"]
    path = log.with_name(ref["path"])
    payload = json.loads(path.read_text())
    if mutation == "missing":
        path.unlink()
    elif mutation == "request":
        with pytest.raises(ValueError, match="requested identity"):
            load_observation_failure_source(event, log, replace(run, seed=32))
        return
    else:
        if mutation == "selection":
            payload["outer_selection"]["selected"] = "forged"
        else:
            source = json.loads(payload["source_json"])
            source["task_id"] = 99
            payload["source_json"] = json.dumps(source)
        data = json.dumps(payload).encode()
        path.write_bytes(data)
        if mutation != "checksum":
            ref["size_bytes"] = len(data)
            ref["sha256"] = hashlib.sha256(data).hexdigest()
            log.write_text(json.dumps(event) + "\n")
    with pytest.raises(ValueError, match="observation failure"):
        load_observation_failure_source(event, log, run)
    with pytest.raises(ValueError, match="observation failure"):
        g.run_generation(run, tmp_path)


def test_missing_reference_or_event_cannot_hide_in_summary(tmp_path: Path) -> None:
    run = request()
    g.run_generation(run, tmp_path)
    log, event = event_at(tmp_path)
    del event["evidence"]
    log.write_text(json.dumps(event) + "\n")
    with pytest.raises(ValueError, match="missing.*evidence"):
        g.run_generation(run, tmp_path)
    log.unlink()
    with pytest.raises(ValueError, match="retained failure event"):
        g.run_generation(run, tmp_path)


def test_insufficient_storage_keeps_failed_source_pending(tmp_path: Path) -> None:
    base = request()
    assert isinstance(base.recipe, p.TabForestRecipe)
    run = replace(base, recipe=replace(base.recipe, base_size=512), max_bytes=65_536)
    result = g.run_generation(run, tmp_path)
    assert result.status == "STORAGE_LIMIT"
    assert result.pending == 1
    assert result.failed == 0
    assert not list(tmp_path.rglob("*-observation.json"))
    assert not list(tmp_path.rglob("*.pending"))
    assert not list(tmp_path.rglob("failures-*.jsonl"))
    resumed = g.run_generation(run, tmp_path)
    assert resumed.pending == 1
    assert resumed.failed == 0


def test_zero_weight_observation_component_needs_no_reserve() -> None:
    observed = request()
    clean = replace(observed, observation=None)
    mixed = g.categorical_source_request(
        (("clean", 1, clean), ("observed", 0, observed)),
        seed=31,
        count=1,
    )
    assert not reserves_observation_evidence(mixed)
    assert reserves_observation_evidence(request(categorical=True))


def test_fitted_construction_inspection_never_reconstructs_backend(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from dataclasses import asdict

    skeleton = p.FunctionalCausalRecipe(
        p.LinearRecipe(rows=16, context_rows=8, features=1, signal_features=1, active_features=1),
        (
            p.FunctionalCausalNode(
                (), p.FrozenLinearFunction(((1.0,),)), p.JointRootBase("gaussian", 1)
            ),
            p.FunctionalCausalNode((0,), p.FrozenLinearFunction(((1.0,),))),
        ),
        ((0, 0),),
        ((1, 0),),
    )
    construction = g.GraphConstruction(
        json.dumps(
            {
                "topology": "fitted",
                "skeleton": asdict(skeleton),
                "fits": [{"node": 1, "plan": asdict(p.FittedTreePlan(rows=32, depth=1))}],
            }
        ),
        91,
    )
    run = replace(request(), recipe=skeleton.task, construction=construction)
    assert g.run_generation(run, tmp_path).failed == 1
    log, event = event_at(tmp_path)
    monkeypatch.setattr(DecisionTreeRegressor, "fit", forbidden)
    monkeypatch.setattr(g.GraphConstruction, "build", forbidden)
    source = g.load_observation_failure_source(event, log, run)
    assert source["seed"] == run.seed
    assert source["task_id"] == run.start
    assert g.run_generation(run, tmp_path).attempted == 0


def test_capture_hash_stays_independent_of_rehashed_payload(tmp_path: Path) -> None:
    run = request()
    g.run_generation(run, tmp_path)
    log, event = event_at(tmp_path)
    path = log.with_name(event["evidence"]["path"])
    payload = json.loads(path.read_text())
    source = json.loads(payload["source_json"])
    source["seed"] += 1
    payload["source_json"] = json.dumps(source)
    data = json.dumps(payload).encode()
    path.write_bytes(data)
    event["evidence"].update(size_bytes=len(data), sha256=hashlib.sha256(data).hexdigest())
    # Even rewriting the event's capture hash cannot silently overwrite its
    # independent attempt receipt. Unkeyed hashes do not authenticate a whole bundle.
    event["source_sha256"] = hashlib.sha256(payload["source_json"].encode()).hexdigest()
    log.write_text(json.dumps(event) + "\n")
    with pytest.raises(ValueError, match="attempt receipt"):
        g.run_generation(run, tmp_path)


def test_cli_retains_observation_failure_and_resumes(tmp_path: Path) -> None:
    import subprocess
    import sys
    from dataclasses import asdict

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
    assert json.loads(first.stdout)["failed"] == 1
    log, event = event_at(out)
    assert g.load_observation_failure_source(event, log, run)["task_id"] == 0
    before = log.read_bytes()
    second = subprocess.run(command, capture_output=True, text=True, timeout=45)
    assert second.returncode == 1, second.stderr
    assert json.loads(second.stdout)["attempted"] == 0
    assert log.read_bytes() == before
