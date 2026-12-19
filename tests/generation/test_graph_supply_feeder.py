"""Staged A100 verification counts every table, the full wall clock and exposed waits."""

import sys
import time
from importlib import import_module
from typing import Any

import pytest
import torch


@pytest.fixture
def feeder(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setattr(sys, "path", ["scripts", "scripts/mixture366", *sys.path])
    return import_module("graph_supply.step_feeder")


def test_stages_match_the_full_width_calibrated_batches_and_resource_limit(feeder: Any) -> None:
    cases = feeder.cases()
    assert [c.rows for c in cases] == [4096, 25000, 60000]
    assert [c.batch for c in cases] == [1, 2, 2]
    for c in cases:
        assert c.count % c.batch == 0
        assert c.workers + 3 <= 24
        assert c.count >= 2 * c.workers
        assert sum(feeder.heads(c).values()) == c.count
        assert all(n % c.batch == 0 for n in feeder.heads(c).values())
        assert c.stratified == (c.rows == 4096)
    assert cases[0].repeat
    assert feeder.REQUIRED_SECONDS == 900


def test_double_bank_reader_pipelines_exact_task_batches_on_cpu(feeder: Any) -> None:
    from multiprocessing import Pipe
    from types import SimpleNamespace

    import numpy as np

    parent, child = Pipe()
    settings = import_module("graph_supply.live_training")
    transport = import_module("graph_supply.transport")
    pin = import_module("graph_supply.pinned")
    received: list[dict[str, Any]] = []
    start = time.monotonic()

    def train(batch: Any, i: int) -> dict[str, Any]:
        assert batch.classification
        assert tuple(batch.values.shape) == (2, 32, 8)
        assert torch.equal(batch.support[:, 0], torch.tensor([0, 1]))
        assert not batch.values.is_pinned()
        return dict(count=2, classification=True, loss=0.2, grad_norm=2.0)

    slots = transport.Slots(2, 32, 8)
    try:
        for i in range(2):
            records: list[dict[str, Any]] = []
            for j in range(2):
                sample = SimpleNamespace(
                    values=np.full((32, 8), i, np.float32),
                    support=np.full(24, j, np.int64),
                    labels=np.full(8, j, np.int64),
                )
                slots.write(i, j, sample, 2)
                records.append(dict(address=i * 2 + j, slot=i * 2 + j, classes=2, group="native"))
            if not i:
                start = time.monotonic()
                parent.send(start)
            parent.send(dict(bank=i, records=records, step=i + 1))
        pin.consume(2, child, slots, torch.device("cpu"), train)
        for i in (1, 2):
            assert parent.recv() == ("copied", i)
            stage, data = parent.recv()
            assert stage == "step"
            received.append(data)
        assert received[1]["addresses"] == [2, 3]
        assert all(r["wait_s"] >= 0 for r in received)
        case = settings.Job(32, 4, 4, 0)
        stats = settings.summarize(case, received, start, batch_size=2)
        assert stats["tables"] == 4
        assert stats["seconds"] >= stats["wait_s"]
        received[1]["addresses"][1] = 1
        with pytest.raises(ValueError, match="repeated"):
            settings.summarize(case, received, start, batch_size=2)
    finally:
        slots.close()
        parent.close()
        child.close()


def test_no_short_interval_or_fast_stage_can_hide_a_failure(feeder: Any) -> None:
    parts = [
        dict(seconds=310.0, flops=310 * 312e12 * 0.33, wait_s=3.0, peak_gib=68.0, mfu=0.33)
        for _ in range(3)
    ]
    result = feeder.gate(parts)
    assert result["passed"]
    assert result["seconds"] == 930
    assert result["mfu"] == pytest.approx(0.33)
    parts[0]["wait_s"] = 15.5
    assert not feeder.gate(parts)["passed"]
    parts[0]["wait_s"] = 0.5
    parts[1]["mfu"] = 0.29
    parts[1]["flops"] = 310 * 312e12 * 0.29
    assert not feeder.gate(parts)["passed"]
    with pytest.raises(ValueError, match="stages"):
        feeder.gate(parts[:2])
    parts[1]["mfu"] = 0.33
    parts[1]["flops"] = 310 * 312e12 * 0.33
    parts[2]["seconds"] = 279.0
    assert not feeder.gate(parts)["passed"]


def test_tall_batches_use_all_scheduled_heads_after_an_explicit_refusal(
    feeder: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    import os
    import subprocess
    import tempfile
    from multiprocessing import Pipe

    import numpy as np

    source = import_module("graph_supply.source")
    live = feeder.live_training
    case = feeder.Trial(10240, 30, 6, 3000, pooled=True, batch=2, stage="B")

    def draw(job: Any) -> tuple[Any, dict[str, Any]]:
        if job.address == 1000003000:
            return None, dict(status="refused", reason="deliberate", **vars(job))
        dtype = np.int64 if job.classes else np.float32
        x = np.broadcast_to(np.float32(job.slot + 1), (case.rows, 512))
        example = source.Example(x, np.zeros(7680, dtype), np.ones(2560, dtype), 0.0, 1.0)
        return example, dict(status="accepted", **vars(job))

    monkeypatch.setattr(live.stream, "produce", draw)
    events: list[dict[str, Any]] = []
    a, b = Pipe()
    with tempfile.TemporaryFile() as f, a, b:
        f.truncate(feeder.Slots.size(2, case.rows, 512))
        code = """from multiprocessing.connection import Connection
import sys
import torch
from graph_supply.pinned import consume
from graph_supply.transport import Slots
slots=Slots(2,10240,512,fd=int(sys.argv[1]))
connection=Connection(int(sys.argv[2]))
def update(batch,step):
    return dict(count=2,classification=batch.classification,loss=float(batch.values[:,0,0].sum()))
consume(15,connection,slots,torch.device('cpu'),update)
"""
        with subprocess.Popen(
            [sys.executable, "-BP", "-c", code, str(f.fileno()), str(b.fileno())],
            pass_fds=(f.fileno(), b.fileno()),
            env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)},
        ) as child:
            b.close()
            try:
                result = live.supply(
                    case,
                    a,
                    f.fileno(),
                    events.append,
                    time.monotonic() + 70.0,
                    batch_size=2,
                    pinned=True,
                )
                assert child.wait(10) == 0
            finally:
                if child.poll() is None:
                    child.kill()
    assert result["tables"] == case.count
    assert result["classification"] == feeder.heads(case)[True]
    assert result["outcomes"]["refused"] == 1
    updates = [r for r in events if r["section"] == "update"]
    assert len(updates) == 15
    assert all(r["loss"] == sum(r["slots"]) + 2 for r in updates)
    assert len({k for r in updates for k in r["addresses"]}) == case.count


def test_audit_checks_task_windows_hidden_time_and_table_counts(feeder: Any) -> None:
    audit = import_module("graph_supply_audit.feeder")
    case = feeder.cases()[2]
    items: list[dict[str, Any]] = []
    for head, tables in feeder.heads(case).items():
        for i in range(2, tables + 1, 2):
            window = (i - 2) % case.target + 2
            step = window == case.target or i == tables
            j = len(items)
            pair = [2 * j, 2 * j + 1]
            items.append(
                dict(
                    step=j + 1,
                    classification=head,
                    addresses=pair,
                    slots=pair,
                    address=pair[0],
                    slot=pair[0],
                    group="typed",
                    count=2,
                    train_s=2.0,
                    pinned=True,
                    full_copy_s=0.1,
                    loss=0.2,
                    grad_norm=2.0 if step else None,
                    window=window,
                    stepped=step,
                    optimizer_step=i // case.target + int(step and window < case.target),
                    allocated_gib=1.0,
                    peak_gib=70.0,
                )
            )
    stats = feeder.learner.rates(
        items, rows=case.rows, features=512, elapsed=31.0, wait=1.0, pooled=True
    )
    stats.update(peak_gib=70.0, updates=4, full_copy_s=1.5)
    assert len(audit.receipts(case, items, stats)) == case.count
    for key, bad in (
        ("pinned", False),
        ("window", 1),
        ("grad_norm", 0.0),
        ("stepped", True),
        ("count", 1),
    ):
        with pytest.raises(ValueError, match="invalid accelerator"):
            audit.receipts(case, [dict(items[0], **{key: bad}), *items[1:]], stats)
    with pytest.raises(ValueError, match="invalid accelerator"):
        audit.receipts(case, items, dict(stats, mfu=1.0))
