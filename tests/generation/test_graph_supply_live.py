"""Cross-process staging and wait accounting for a real, non-simulated learner."""

import sys
import time
from concurrent.futures import ThreadPoolExecutor
from importlib import import_module
from multiprocessing import Pipe
from typing import Any

import numpy as np
import pytest


@pytest.fixture
def live(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setattr(sys, "path", ["scripts", "scripts/mixture366", *sys.path])
    return import_module("graph_supply.live_training")


def test_two_banks_cross_the_learner_process_and_acknowledge_before_reuse(live: Any) -> None:
    from types import SimpleNamespace

    rows = 32
    with live.backing(rows) as f:
        writer = live.Slots(1, rows, 512, fd=f.fileno())
        reader = live.Slots(1, rows, 512, fd=f.fileno())

        def example(n: int) -> Any:
            return SimpleNamespace(
                values=np.full((rows, 512), n, np.float32),
                support=np.zeros(24, np.int64),
                labels=np.ones(8, np.int64),
            )

        meta = [dict(classes=2)]
        writer.write(1, 0, example(3), 2)
        writer.write(0, 0, example(4), 2)
        reader.view(1, meta).check(1, rows, 512)
        assert np.all(reader.view(1, meta).values == 3)
        assert np.all(reader.view(0, meta).values == 4)
        with pytest.raises(ValueError, match="size"):
            live.Slots(1, rows * 2, 512, fd=f.fileno())
        reader.close()
        writer.close()
    assert f.closed


def test_delay_in_delivery_is_charged_even_if_learner_is_fast(live: Any) -> None:
    from types import SimpleNamespace

    case = live.Job(rows=32, count=4, workers=2, offset=0)

    def slow_stream(n: int) -> dict[str, Any]:
        return dict(classes=2, slot=n, address=100 + n, group="typed", location=0.0, scale=1.0)

    with live.backing(case.rows) as f, ThreadPoolExecutor(1) as pool:
        slots = live.Slots(1, case.rows, 512, fd=f.fileno())
        frames: list[float] = []

        def update(tensors: Any, i: int) -> dict[str, Any]:
            frames.append(float(tensors.values[0, 0, 0]))
            return dict(classification=True, count=1, loss=0.1, grad_norm=2.3)

        a, b = Pipe()
        future = pool.submit(live.consume, case, b, slots, live.torch.device("cpu"), update)
        start = time.monotonic()
        a.send(start)
        receipts: list[dict[str, Any]] = []
        for i in range(1, case.count + 1):
            bank = (i - 1) % 2
            inp = SimpleNamespace(
                values=np.full((case.rows, 512), i, np.float32),
                support=np.zeros(24, np.int64),
                labels=np.ones(8, np.int64),
            )
            slots.write(bank, 0, inp, 2)
            time.sleep(0.01)
            a.send(dict(bank=bank, step=i, records=[slow_stream(i)]))
            assert a.poll(5)
            assert a.recv() == ("copied", i)
            assert a.poll(5)
            typ, row = a.recv()
            assert typ == "step"
            receipts.append(row)
        future.result(timeout=3)
        a.close()
        b.close()
        slots.close()
        assert frames == [1.0, 2.0, 3.0, 4.0]
        stats = live.summarize(case, receipts, start)
        assert stats["tables"] == case.count
        assert stats["wait_s"] >= 0.04
        assert not stats["wait_passed"]
        assert stats["seconds"] == pytest.approx(sum(r["wait_s"] + r["train_s"] for r in receipts))
        with pytest.raises(ValueError, match="incomplete"):
            live.summarize(case, receipts[1:], start)
        receipts[-1]["address"] = receipts[0]["address"]
        with pytest.raises(ValueError, match="repeated"):
            live.summarize(case, receipts, start)


def test_stage_configuration_preserves_the_frozen_source_roles(live: Any) -> None:
    gpu = import_module("graph_supply.gpu_budget")
    from decimal import Decimal

    for phase, rows in [("live", 4096), ("live25", 25000), ("live60", 60000)]:
        case = live.configuration(phase)
        assert case.rows == rows
        assert case.workers + 2 <= 64
        assert case.count >= 2 * case.workers
        assert gpu.maximum_usd(phase) < Decimal("2")
        assert gpu.resources(phase)["cpu"] == (64, 64)
        quotas = live.stream.quotas(case.count, tall=case.rows > 4096)
        assert sum(v for (group, _), v in quotas.items() if group == "equal") == (
            case.count * 13 // 200 if rows == 4096 else 0
        )


def test_fresh_learner_reads_the_right_addresses_after_refusal(
    live: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    import subprocess

    source = import_module("graph_supply.source")
    case = live.Job(25000, 6, 3, 2000)

    def generate(job: Any) -> tuple[Any, dict[str, Any]]:
        if job.address == 1000002000:
            return None, dict(status="refused", reason="deliberate", **vars(job))
        dtype = np.int64 if job.classes else np.float32
        return source.Example(
            np.full((case.rows, 512), job.slot + 1, np.float32),
            np.zeros(18750, dtype),
            np.ones(6250, dtype),
            0.0,
            1.0,
        ), dict(status="accepted", **vars(job))

    monkeypatch.setattr(live.stream, "produce", generate)
    events: list[dict[str, Any]] = []
    a, b = Pipe()
    with live.backing(case.rows) as f:
        code = """from multiprocessing.connection import Connection
import sys
import torch
from graph_supply.live_training import Job, Slots, consume
case=Job(25000,6,3,2000)
slots=Slots(1,case.rows,512,fd=int(sys.argv[1]))
connection=Connection(int(sys.argv[2]))
def update(batch,step):
    loss=float(batch.values[0,0,0])
    return dict(count=1,classification=batch.classification,loss=loss,grad_norm=1.)
consume(case,connection,slots,torch.device("cpu"),update)
"""
        import os

        with subprocess.Popen(
            [sys.executable, "-BP", "-c", code, str(f.fileno()), str(b.fileno())],
            pass_fds=(f.fileno(), b.fileno()),
            env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)},
        ) as child:
            b.close()
            try:
                result = live.supply(case, a, f.fileno(), events.append, time.monotonic() + 70.0)
                assert child.wait(10) == 0
            finally:
                a.close()
                if child.poll() is None:
                    child.kill()
    assert result["tables"] == case.count
    assert any(r["section"] == "attempt" and r["status"] == "refused" for r in events)
    updates = [r for r in events if r["section"] == "update"]
    assert len(updates) == case.count
    assert all(r["loss"] == r["slot"] + 1 for r in updates)
    assert len({r["address"] for r in updates}) == case.count
