"""Follow-up checks use the real learner clocks without creating continuation state."""

import sys
from importlib import import_module
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import numpy as np
import pytest
import torch


@pytest.fixture
def session(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setattr(sys, "path", ["scripts", "scripts/mixture366", *sys.path])
    return import_module("rehearsal.next_run.session")


def tiny() -> Any:
    variable = import_module("graph_supply.variable")
    campaign = import_module("graph_supply.campaign")
    relay = import_module("graph_supply.relay")

    def role(s: int) -> tuple[str, int, None]:
        return ("typed", 2 if s % 2 else 0, None)

    def layout(g: Any) -> Any:
        shape = SimpleNamespace(rows=g.rows, width=g.width, batch=len(g.slots), options=dict)
        shape.balanced = lambda: shape
        return shape

    case = SimpleNamespace(
        stage="A",
        count=200,
        offset=campaign.window_start(campaign.REHEARSAL, 200),
        pages=4,
        seed=3,
        role=role,
        calibrated=True,
        schedule=layout,
        series=lambda: [variable.Group(128, 2, tuple(range(s, 200, 4))) for s in range(4)],
    )
    trial = relay.Series((case,))
    trial.limits = (1, 3, 4)
    return trial


def page(s: int) -> Any:
    transport = import_module("graph_supply.transport")
    campaign = import_module("graph_supply.campaign")
    offset = campaign.window_start(campaign.REHEARSAL, 200)
    dtype = np.int64 if s % 2 else np.float32
    x = np.full((50, 128, 2), 0.1 * (s + 1), dtype=np.float32)
    x[:, 1, 0] = np.arange(50)
    return transport.Batch(
        x,
        np.arange(50 * 96, dtype=dtype).reshape(50, -1) % 2,
        np.full((50, 32), 1 if s % 2 else 1e22, dtype=dtype),
        tuple(
            dict(
                slot=i,
                address=offset + i * campaign.PAGE_STRIDE,
                classes=2 if s % 2 else 0,
                location=0.0,
                scale=1.0,
            )
            for i in range(s, 200, 4)
        ),
    )


def source(s: int, run: Any, *, wrong: bool = False) -> Any:
    pinned = import_module("graph_supply.pinned")
    raw = page(s)
    if wrong:
        raw.records[0]["address"] = 1
    copy = pinned.Copy(run.device, prepare=run.prepare_batch)
    return pinned.Prepared(copy, raw, dict(gid=s))


def test_diagnostic_learns_all_positions_with_real_optimizers_and_raw_tail_evidence(
    session: Any,
) -> None:
    gpu = import_module("graph_supply.variable_gpu")
    series = tiny()
    run = session.Session(series, torch.device("cpu"), profile="cpu")
    with pytest.raises(ValueError, match="incomplete"):
        run.boundary(expected=200, end=True)
    pages = SimpleNamespace(read=Mock(side_effect=[page(s) for s in range(4)]))
    pipe = SimpleNamespace(
        poll=Mock(return_value=True),
        recv=Mock(side_effect=[0.0, *(dict(gid=s) for s in range(4))]),
        send=Mock(),
    )
    gpu.consume(series.cases[0], pages, pipe, run.device, run.windows, series=series, session=run)
    events = [msg.args[0][1] for msg in pipe.send.call_args_list if msg.args[0][0] == "step"]
    assert len(events) == 4
    for s, row in enumerate(events):
        assert row["phase"] == (0 if s == 0 else 2 if s == 3 else 1)
        if s % 2:
            assert not row["query_stats"]
        else:
            assert row["query_stats"]["max_abs_z"] == pytest.approx(1e22)
            assert row["loss"] < 100
        assert row["stepped"] == (s >= 2)
        assert row["learning_rate"] == (1e-7 if s >= 2 else None)
        assert row["model_s"] > 0
    run.boundary(expected=200, end=True)
    assert all(w.tables == 100 and w.step == 1 for w in run.windows.values())
    assert len(run.unique.seen) == 200
    assert run.worst.maximum > 1e21


def test_reject_replayed_inputs_missing_hook_and_cross_phase_staging(
    session: Any,
) -> None:
    device = torch.device("cpu")
    series = tiny()
    run = session.Session(series, device, profile="cpu")
    batch = source(0, run)
    with pytest.raises(ValueError, match="replay"):
        run.verify_series(series, replay=True)
    with pytest.raises(ValueError, match="unbound"):
        run.add(batch.batch, last=False, source=source(2, run))
    with pytest.raises(ValueError, match="duplicate"):
        run.prepare_batch(page(0))
    other = source(1, run)
    with pytest.raises(ValueError, match="phase"):
        run.add(other.batch, last=False, source=other)
    assert run.cursor == 0


def test_wrong_campaign_address_fails_before_the_first_backward(session: Any) -> None:
    run = session.Session(tiny(), torch.device("cpu"), profile="cpu")
    delivered = source(0, run, wrong=True)
    with pytest.raises(ValueError, match="proposal address"):
        run.add(delivered.batch, last=False, source=delivered)
    assert run.cursor == 0
    assert not run.windows[False].pending


def test_loader_hashes_raw_labels_before_preparing_the_training_target(session: Any) -> None:
    pinned = import_module("graph_supply.pinned")
    receipts = import_module("graph_supply.input_replay")
    raw = page(0)
    sha = receipts.digest(raw)
    device = torch.device("cpu")
    run = session.Session(tiny(), device, profile="cpu")
    control = pinned.Copy(device).transfer(raw)
    loader = pinned.Copy(device, prepare=run.prepare_batch)
    actual = pinned.Prepared(loader, raw, dict(gid=0, expected_sha256=sha))
    assert actual.sha256 == sha == receipts.digest(raw)
    assert control.labels[0, 0].item() == pytest.approx(1e22)
    assert actual.batch.labels[0, 0].item() == 32
    raw.labels[:] = 0.0
    raw.values[:] = 0.0
    assert actual.batch.values[0, 0, 0].item() == pytest.approx(0.1)
    assert actual.unchanged()
    assert run.worst.example.labels[0, 0] == pytest.approx(1e22)
    with pytest.raises(ValueError, match="digest differs"):
        pinned.Prepared(loader, raw, dict(gid=0, expected_sha256=sha))
