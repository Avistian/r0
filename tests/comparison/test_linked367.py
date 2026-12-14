"""Simulated #367 records at the default decision CLI. No GPU calls or training."""

import csv
import hashlib
import json
import runpy
from dataclasses import asdict
from pathlib import Path
from typing import Any

import pytest
import torch

from r0.modules import model, training
from r0.modules.training.lib.checkpoints import save_checkpoint

DOC = dict[str, Any]
HELPERS = runpy.run_path(str(Path(__file__).with_name("test_decision.py")))
ID = dict(run_id="synthetic-run", attempt_id="synthetic-attempt")


def sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def write(path: Path, value: DOC | list[DOC]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(value, list):
        raw = "".join(json.dumps(r) + "\n" for r in value).encode()
    else:
        raw = json.dumps(value, sort_keys=True).encode()
    path.write_bytes(raw)
    return sha(raw)


def publish(root: Path, proof: DOC) -> str:
    rows: list[DOC] = []
    tasks: list[DOC] = []
    for slot in range(10000):
        identity = f"{slot:064x}"
        payload = f"{slot + 10000:064x}"
        tasks.append(dict(identity=identity, stratum="periodic", size=5, sha256=payload))
        rows.append(
            dict(
                attempted=True,
                accepted=True,
                selected=True,
                decision="scheduled",
                identity=identity,
                source_sha256=f"{slot + 20000:064x}",
                sha256=payload,
                size=5,
                task_type="binary",
                classes=2,
                active=8,
                shape="ordinary",
                family="periodic",
                slot=slot,
                failure=None,
            )
        )
    rows.extend(
        [
            dict(
                attempted=True,
                accepted=False,
                selected=False,
                decision="refused",
                slot=None,
                failure="quality",
            )
        ]
        * 2000
    )
    body = dict(recipe="a" * 64, tasks=tasks)
    common = dict(
        identity=sha(json.dumps(body, sort_keys=True).encode()),
        plan="b" * 64,
        ledger=write(root / "selection.jsonl", rows),
    )
    schedule = write(root / "ready/schedule.json", dict(**body, **common))
    block = dict(
        rows=4096,
        context=3072,
        arm="nine-wide",
        recipe=body["recipe"],
        attempts=1200,
        status="READY",
    )
    receipt = dict(
        **common,
        version="pilot-367-schedule-v1",
        arm="nine-wide",
        seed=36701,
        schedule=schedule,
        status="READY",
        window=32,
        tasks=10000,
        examples=10240000,
        attempts=12000,
        refused=2000,
        decisions=dict(scheduled=10000, refused=2000),
        prep_seconds=4,
        assembly_seconds=3,
        payload_bytes=50000,
        blocks=[dict(block, block=i) for i in range(86, 96)],
        recipe=body["recipe"],
    )
    proof.update(
        published="published.json", published_sha256=write(root / "published.json", receipt)
    )
    audit = dict(
        status="PACKED", arm="nine-wide", publication=proof["published_sha256"], widths={"8": 10000}
    )
    proof.update(audit="audit.json", audit_sha256=write(root / "audit.json", audit))
    return sha(
        json.dumps(
            dict(manifest=common["identity"], passes=1, batch_datasets=4), sort_keys=True
        ).encode()
    )


def capture(root: Path, proof: DOC, source: str) -> DOC:
    spec = model.LearnerConfig.a100(scale="small", max_features=512)
    # Capture checkpoint bytes from a CPU-only, untrained learner. All run metadata is simulated.
    learner = model.TinyLearner(spec, rng=torch.Generator().manual_seed(36701))
    config = asdict(
        training.TrainingConfig(
            model=spec,
            seed=36701,
            max_steps=200,
            checkpoint_steps=200,
            learning_rate_schedule="linear-cooldown",
            log_every=10,
        )
    )
    config["device"] = "cuda"
    state = dict(
        **ID,
        config=config,
        model=learner.state_dict(),
        steps=200,
        tasks=800,
        examples=819200,
        environment=dict(device="cuda", device_name="A100 simulated"),
        source=dict(identity=source, cursor=800),
    )
    path = save_checkpoint(root / "training/checkpoints", state)
    pin = sha((path / "manifest.json").read_bytes())
    events: list[DOC] = []
    trace: list[DOC] = [
        dict(event="attempt_started", config=config, source_identity=source),
        dict(event="pilot_attempt", arm="nine-wide", seed=36701, batch=4, phase="probe"),
    ]
    for i in range(200):
        events.append(dict(event="batch_consumed", datasets=4, targets=4096))
        ids: list[str] = []
        for slot in range(i * 4, i * 4 + 4):
            task = f"{slot:064x}"
            ids.append(task)
            events.append(
                dict(event="consumed", key=task, task_id=task, exposure=slot, targets=1024)
            )
        trace.append(
            dict(event="step", step=i + 1, tasks=4 * (i + 1), examples=4096 * (i + 1), task_ids=ids)
        )
    trace.extend(
        [
            dict(event="checkpoint", step=200, sha256=pin),
            dict(event="attempt_finished", status="COMPLETED", step=200),
        ]
    )
    trace_pin = write(
        root / "training/attempts/synthetic-attempt/trace.jsonl", [dict(r, **ID) for r in trace]
    )
    consumed = write(root / "consumption-0/events.jsonl", events)
    receipt = json.loads((root / "published.json").read_bytes())
    return dict(
        status="COMPLETED",
        publication=proof["published_sha256"],
        schedule=receipt["schedule"],
        arm="nine-wide",
        seed=36701,
        run_id=ID["run_id"],
        attempts=[ID["attempt_id"]],
        steps=200,
        probe=True,
        batch_datasets=4,
        tasks=800,
        examples=819200,
        seconds=200,
        tables_per_second=4,
        wait_fraction=0.1,
        peak_gib=12,
        training_tflops=31.2,
        mfu=0.1,
        precision="bf16",
        optimizer="AdamW",
        stage_a_peak_gib=None,
        launch_authorized=False,
        weights=model.weight_fingerprint(learner),
        consumption_sha256=[consumed],
        trace_sha256=[trace_pin],
        log_every=10,
        audit_sha256=proof["audit_sha256"],
        checkpoints=[dict(step=200, path=str(path), manifest_sha256=pin)],
    )


def costs(root: Path, proof: DOC, measurement: DOC) -> None:
    charges = dict(
        generation="0.1",
        rejects="0.1",
        training="0.5",
        validation="0.2",
        storage="0.1",
        transfer="0",
    )
    usage = dict(
        source="simulated",
        timestamp_utc="2026-12-13T10:00:00Z",
        device="A100",
        cpu_seconds=1,
        gpu_seconds=200,
        runtime_seconds=300,
        storage_byte_seconds=1000,
        estimate_usd="1",
        reserved_usd="1",
        settled_usd="UNKNOWN",
    )
    base = dict(**ID, status="completed", kind="experiment")
    protocol = dict(split="synthetic")
    trace = root / "training/attempts/synthetic-attempt/trace.jsonl"
    config = json.loads(trace.read_bytes().splitlines()[0])["config"]
    rec = dict(
        version=1,
        protocol_sha256=sha(json.dumps(protocol).encode()),
        evidence=dict(
            **base,
            protocol=protocol,
            seeds=dict(training=36701),
            config=config,
            usage=dict(**usage, charges_usd=charges),
            checkpoint=dict(sha256=measurement["checkpoints"][0]["manifest_sha256"]),
        ),
    )
    path = "results/runs/synthetic.json"
    row = dict(
        record=path,
        record_sha256=write(root / path, rec),
        **base,
        protocol_sha256=sha(json.dumps(protocol).encode()),
        **usage,
        **{k + "_usd": v for k, v in charges.items()},
    )
    ledger = root / "results/budget-ledger.csv"
    with ledger.open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(row))
        writer.writeheader()
        writer.writerow(row)
    proof.update(
        budget_ledger="results/budget-ledger.csv", budget_ledger_sha256=sha(ledger.read_bytes())
    )


def test_probe_join_and_rehashed_corruption(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    packet = HELPERS["packet"](tmp_path)
    entry = packet["probe"]
    HELPERS["update_cost"](tmp_path, entry, arm="nine-wide", run_id=ID["run_id"])
    proof: DOC = dict(kind="experiment")
    source = publish(tmp_path, proof)
    measurement = capture(tmp_path, proof, source)
    costs(tmp_path, proof, measurement)

    def verify(**changes: Any) -> DOC:
        proof.update(
            measurement="measurement.json",
            measurement_sha256=write(tmp_path / "measurement.json", dict(measurement, **changes)),
        )
        entry.update(proof="proof.json", proof_sha256=write(tmp_path / "proof.json", proof))
        return HELPERS["decide"](tmp_path, packet, monkeypatch, fixture=False)

    report = verify()
    assert report["status"] == "PRICED", report
    link = report["proofs"]["probe"]
    assert link["accounting"]["settled_usd"] == "UNKNOWN"
    assert link["consumed_families"] == {"periodic": 800}
    proof["kind"] = "fixture"
    assert verify()["status"] == "INVALID"
    proof["kind"] = "experiment"
    for change in (
        dict(status="FIXTURE_ONLY"),
        dict(audit_sha256="f" * 64),
        dict(precision="fp32"),
        dict(seconds=1),
        dict(publication="c" * 64),
        dict(arm="native"),
        dict(probe=False),
    ):
        assert verify(**change)["status"] == "INVALID"
    assert "weights" in verify(weights="d" * 64)["reason"]
    assert (
        "trace"
        in verify(checkpoints=[dict(measurement["checkpoints"][0], manifest_sha256="d" * 64)])[
            "reason"
        ]
    )
    events = tmp_path / "consumption-0/events.jsonl"
    rows = [json.loads(line) for line in events.read_bytes().splitlines()]
    rows[1], rows[2] = rows[2], rows[1]
    assert "consumption" in verify(consumption_sha256=[write(events, rows)])["reason"]
    rows[1], rows[2] = rows[2], rows[1]
    write(events, rows)
    HELPERS["update_cost"](tmp_path, entry, observed_usd=0.5)
    assert "cost" in verify()["reason"]
    ledger = tmp_path / proof["budget_ledger"]
    ledger.write_bytes(ledger.read_bytes().replace(b"0.5", b"0.0"))
    proof["budget_ledger_sha256"] = sha(ledger.read_bytes())
    assert "category" in verify()["reason"]


def test_arena_arm_and_checkpoint_must_match_measured_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    packet = HELPERS["packet"](tmp_path)
    entry = packet["probe"]
    HELPERS["update_cost"](tmp_path, entry, arm="nine-wide", run_id=ID["run_id"])
    proof: DOC = dict(kind="experiment")
    source = publish(tmp_path, proof)
    measurement = capture(tmp_path, proof, source)
    costs(tmp_path, proof, measurement)
    proof.update(
        measurement="measurement.json",
        measurement_sha256=write(tmp_path / "measurement.json", measurement),
    )
    entry.update(proof="proof.json", proof_sha256=write(tmp_path / "proof.json", proof))
    arm = HELPERS["run_record"](tmp_path, "native", (0.5,) * 3)
    packet["S1"] = {"native": arm}
    path = tmp_path / arm["evaluation"]
    arena = json.loads(path.read_bytes())
    wrong = dict(
        measurement,
        tables_per_second=50,
        arm="native",
        probe=False,
        steps=2500,
        tasks=10000,
        examples=10240000,
        run_id=arena["run_id"],
        weights=arena["weights_sha256"],
    )
    screen = dict(
        proof, measurement="screen.json", measurement_sha256=write(tmp_path / "screen.json", wrong)
    )
    arm.update(
        proof="screen-proof.json", proof_sha256=write(tmp_path / "screen-proof.json", screen)
    )
    result = HELPERS["decide"](tmp_path, packet, monkeypatch, fixture=False)
    assert result["status"] == "INVALID"
    assert "arena" in result["reason"]
    arena.update(arm="history", checkpoint_sha256=measurement["checkpoints"][0]["manifest_sha256"])
    arm["evaluation_sha256"] = write(path, arena)
    result = HELPERS["decide"](tmp_path, packet, monkeypatch, fixture=False)
    assert result["status"] == "INVALID"
    assert "arena" in result["reason"]

    arena.update(
        arm="native",
        query_evidence={
            "version": "tabarena-367-queries-v1",
            "queries": sum(r["queries"] for r in arena["datasets"]),
            "sha256": "c" * 64,
        },
    )
    arm["evaluation_sha256"] = write(path, arena)
    screen.update(queries="fake-queries.json")
    (tmp_path / "fake-queries.json").write_text("{}")
    arm["proof_sha256"] = write(tmp_path / "screen-proof.json", screen)
    result = HELPERS["decide"](tmp_path, packet, monkeypatch, fixture=False)
    assert result["status"] == "INVALID"
    assert "digest" in result["reason"]
