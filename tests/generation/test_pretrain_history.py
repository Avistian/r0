"""An apparently valid last segment cannot replace evidence of earlier successful returns."""

import json
from decimal import Decimal
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest


@pytest.fixture
def campaign(pretrain_scripts: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    api = import_module("pretrain.launch")
    root = tmp_path / "run"
    root.mkdir()
    args = SimpleNamespace(
        tables=40_000_000,
        segment=4,
        schedule=tmp_path,
        root=root,
        ledgers=tmp_path,
        evidence_dir=None,
        dev_tables=None,
    )
    calls: list[dict[str, Any]] = []
    first = 0
    for stage, cursor, tables in (
        ("A", 0, 10_000),
        ("A", 10_000, 36_390_000),
        ("B", 0, 2_800_000),
        ("C", 0, 400_000),
        ("C", 400_000, 400_000),
    ):
        calls.append(
            dict(stage=stage, cursor=cursor, first=first, tables=tables, windows=1, timeout=800)
        )
        first += tables
    reports: dict[str, Any] = {}
    visited: list[str] = []

    def verify(job: Path, stage: Path) -> Any:
        api.audit.stored(job)
        visited.append(job.name)
        return reports[job.name]

    def latest(folder: Path) -> Any:
        return None, json.loads((folder / "latest.json").read_bytes())

    def read(folder: Path, digest: str) -> Any:
        return json.loads(api.deferred.receipt_path(folder, digest).read_bytes())

    monkeypatch.setattr(api.funding, "SEALED", {})
    monkeypatch.setattr(api.prepare, "read", Mock(return_value=[]))
    monkeypatch.setattr(api.segments, "partition", Mock(return_value=calls))
    monkeypatch.setattr(api.audit, "verify", verify)
    monkeypatch.setattr(api.checkpoint_store, "latest", latest)
    spec = SimpleNamespace(COUNTS=(36_400_000, 2_800_000, 800_000))
    monkeypatch.setattr(api.engine, "Campaign", Mock(return_value=spec))
    monkeypatch.setattr(api.deferred, "read", read)
    monkeypatch.setattr(api.deferred, "approved", Mock(return_value={}))
    monkeypatch.setattr(api.checkpoint_store, "_load", Mock(return_value={"step": 8500}))
    monkeypatch.setattr(api.readiness, "restore", Mock(return_value=True))
    monkeypatch.setattr(api.readiness, "final_review", Mock(return_value=None))
    ledger = tmp_path / api.funding.LEDGER
    selection = api.engine.descriptor(args.tables, [])
    save = api.on_track._commit
    sha = api.on_track.file_digest
    total = Decimal(0)
    approvals: dict[str, Any] = {}
    prior = None
    digest = None
    rows: list[dict[str, Any]] = []
    jobs: list[Path] = []
    steps = 0
    for i, call in enumerate(calls):
        packet = api.request(selection, calls, i, "a" * 40, "b" * 64)
        packet.update(
            previous_counts=prior,
            previous_audit=digest,
            parents=[x["checkpoint"] for x in approvals.values()],
            approvals=approvals.copy(),
        )
        record = api.funding.record(packet, total, "local")
        total += Decimal(record["usd"])
        rows.append(record)
        job = root / packet["job"]
        job.mkdir()
        jobs.append(job)
        folder = root / packet["stage"]
        (folder / "offline").mkdir(parents=True, exist_ok=True)
        checkpoint = str(i + 1) * 64
        applied = (74, 9100, 6800, 5000, 3500)[i]
        steps = (steps if call["cursor"] else 0) + applied
        save(
            folder / "latest.json", dict(cursor=call["cursor"] + call["tables"], sha256=checkpoint)
        )
        save(job / "reservation.json", record)
        save(
            job / "handoff.json",
            dict(files={"latest.json": sha(folder / "latest.json"), "stage-0.pt": checkpoint}),
        )
        for name in ("events.jsonl.gz", "metrics.json", "trace.jsonl.gz"):
            (job / name).write_bytes(b"fixture")
        files = {
            job.name + "/" + f.name: sha(f) for f in job.iterdir() if f.name != "reservation.json"
        }
        save(job / "result.json", dict(exit_code=0, files=files, app="local", call=str(i)))
        equal = call["tables"] // 200 * 13 if call["stage"] == "A" else 0
        reports[job.name] = dict(
            job=job.name,
            revision=packet["revision"],
            stage=call["stage"],
            start=call["cursor"],
            end=call["cursor"] + call["tables"],
            short_wait=0.01,
            hardware=dict(
                wait_fraction=0.02,
                compute_mfu=0.38,
                active_mfu=0.35,
                max_allocated_gib=68.2,
                tables=call["tables"],
            ),
            counts=dict(fits=call["tables"] - equal - 100, additional=100, equal=equal),
            updates=dict(classification=applied - 20, regression=20),
            exact=100 if call["stage"] == "C" else 0,
            refusals=120,
        )
        _, prior = api.audit_result(root, record)
        digest = sha(job / "audit.json")
        partial = i in (0, 3)
        scopes = ["fast", call["stage"]] + ["fast"] * (steps // 5000)
        if not partial:
            scopes.append(call["stage"])
        results = [
            dict(sha256=str(j) * 64, scores=dict(scope=name, loss=0.7))
            for j, name in enumerate(scopes)
        ]
        receipt = dict(
            checkpoint=checkpoint, status="PARTIAL" if partial else "PASS", results=results
        )
        approvals[call["stage"]] = receipt
        save(api.deferred.receipt_path(folder, checkpoint), receipt)
    ledger.write_text("".join(json.dumps(r) + "\n" for r in rows))
    visited.clear()
    return SimpleNamespace(
        api=api,
        args=args,
        ledger=ledger,
        rows=rows,
        jobs=jobs,
        reports=reports,
        visited=visited,
        completed=jobs[-1] / "completed.json",
    )


def test_completion_requires_all_prior_audits(campaign: Any) -> None:
    (campaign.jobs[0] / "audit.json").unlink()
    with pytest.raises((ValueError, FileNotFoundError)):
        campaign.api.verify_last(campaign.args)
    assert not campaign.completed.exists()


@pytest.mark.parametrize(
    "damage",
    [
        "reservation",
        "return",
        "trace",
        "approval",
        "parent",
        "counts",
        "wait",
        "rehashed",
        "prefix",
    ],
)
def test_completion_rejects_an_inconsistent_prefix(campaign: Any, damage: str) -> None:
    c = campaign
    job = c.jobs[0]
    save = c.api.on_track._commit
    if damage == "reservation":
        (job / "reservation.json").unlink()
    elif damage == "return":
        save(job / "result.json", dict(exit_code=1))
    elif damage == "trace":
        (job / "trace.jsonl.gz").write_bytes(b"corrupt")
    elif damage == "approval":
        (c.args.root / "A" / "offline" / ("1" * 64 + ".json")).unlink()
    elif damage in {"parent", "counts", "prefix"}:
        packet = c.rows[-1]["packet"]
        if damage == "parent":
            packet["parents"][0] = "f" * 64
        elif damage == "prefix":
            packet["previous_audit"] = "f" * 64
        else:
            packet["previous_counts"]["graphs"] -= 1
            packet["previous_counts"]["extra_draws"] += 1
    else:
        saved = json.loads((job / "audit.json").read_bytes())
        if damage == "wait":
            saved["hardware"]["wait_fraction"] = 0.08
            c.reports[job.name]["hardware"]["wait_fraction"] = 0.08
        else:
            saved["hardware"]["active_mfu"] = 0.48
        save(job / "audit.json", saved)
        c.rows[1]["packet"]["previous_audit"] = c.api.on_track.file_digest(job / "audit.json")
    for folder, row in zip(c.jobs, c.rows, strict=True):
        if (folder / "reservation.json").exists():
            save(folder / "reservation.json", row)
    c.ledger.write_text("".join(json.dumps(r) + "\n" for r in c.rows))
    with pytest.raises((ValueError, FileNotFoundError, c.api.stability.Stop)):
        c.api.verify_last(c.args)
    assert not c.completed.exists()


def test_completion_replays_every_segment_and_binds_final_receipt(campaign: Any) -> None:
    c = campaign
    assert c.api.verify_last(c.args) == 0
    complete = json.loads(c.completed.read_bytes())
    assert c.visited == [job.name for job in c.jobs]
    assert complete["counts"] == dict(
        tables=40_000_000,
        graphs=37_633_500,
        extra_draws=500,
        equal=2_366_000,
        refusals=600,
        exact=200,
    )
    assert complete["audit_sha256"] == c.api.on_track.file_digest(c.jobs[-1] / "audit.json")
    assert complete["segments"] == 5
    expected = complete["audit_sha256"]
    for folder in reversed(c.jobs):
        assert c.api.on_track.file_digest(folder / "audit.json") == expected
        summary = json.loads((folder / "audit.json").read_bytes())
        reservation = folder / "reservation.json"
        assert summary["reservation_sha256"] == c.api.on_track.file_digest(reservation)
        expected = json.loads(reservation.read_bytes())["packet"]["previous_audit"]
    assert expected is None


def test_intermediate_verification_checks_prior_seals_without_replaying_old_work(
    campaign: Any,
) -> None:
    c = campaign
    c.args.segment = 2
    c.ledger.write_text("".join(json.dumps(r) + "\n" for r in c.rows[:3]))
    assert c.api.verify_last(c.args) == 0
    assert c.visited == [c.jobs[2].name]
    (c.jobs[0] / "audit.json").write_bytes(b"{}")
    with pytest.raises(ValueError, match="prior reservation or audit"):
        c.api.verify_last(c.args)
    assert not c.completed.exists()


@pytest.mark.parametrize("damage", ["empty", "overdue", "rescore"])
def test_partial_review_must_be_the_due_prefix_even_if_saved_copies_agree(
    campaign: Any, damage: str
) -> None:
    c = campaign
    last = c.rows[-1]
    review = last["packet"]["approvals"]["C"]
    assert len(review["results"]) == 3  # C entry and the 5,000-update fast check
    if damage == "empty":
        review["results"].clear()
    elif damage == "overdue":
        review["results"].pop()
    else:
        review["results"][-1]["scores"]["loss"] = 0.5
    save = c.api.on_track._commit
    save(c.api.deferred.receipt_path(c.args.root / "C", review["checkpoint"]), review)
    save(c.jobs[-1] / "reservation.json", last)
    c.ledger.write_text("".join(json.dumps(r) + "\n" for r in c.rows))
    with pytest.raises(ValueError, match="review history"):
        c.api.verify_last(c.args)
    assert not c.completed.exists()
