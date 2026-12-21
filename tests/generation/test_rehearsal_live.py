"""Cumulative progress separates completed, applied, and durable examples."""

import sys
from importlib import import_module
from typing import Any

import pytest


@pytest.fixture
def live(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setattr(sys, "path", ["scripts", *sys.path])
    return import_module("rehearsal.live")


def message(tables: int, applied: int, group: int, b: int = 2, norm: str = "None") -> str:
    return (
        f"stage=training group=1/10 gid={group} rows=400 width=20 batch={b} "
        f"loss=0.25 grad_norm={norm} peak_gib=33.2 processed_tables={tables}/1000000 "
        f"progress_pct=99.76 optimizer_tables={applied}"
    )


def meter(live: Any) -> Any:
    stage = dict(
        goals=[780, 1620],
        peak=2.5e-5,
        steps=[44, 87],
        windows=[
            dict(
                start=997600,
                values=[0, 0],
                batches=[[1, 400, 20, 2], [0, 400, 20, 2], [1, 400, 20, 2]],
            )
        ],
    )
    return live.Meter("C", 997600, stage)


def test_progress_distinguishes_checkpoint_before_last_batch_notice(live: Any) -> None:
    m = meter(live)
    m.note("stage=feeder group=1/10 gid=0 ready=8 accepted=101 refused=124")
    assert m.total == 997600
    m.note(message(997602, 997600, 0))
    assert m.applied == 997600
    assert m.total == 997602
    m.note(message(997604, 997602, 1, norm="0.14"))
    assert m.applied == 997602
    assert m.saved == 997600
    m.note(
        "stage=checkpoint stage_name=C committed=6 processed_tables=997606/1000000 "
        "progress_pct=99.76 optimizer_tables=997606"
    )
    assert m.total == m.saved == m.applied == 997606
    m.note(message(997606, 997606, 2, norm="0.17"))
    assert m.total == 997606
    assert m.shown == [2, 4]
    assert m.rate(1) > 0
    assert "0.2500" in m.training()


def test_progress_refuses_lost_or_replayed_learner_notices(live: Any) -> None:
    with pytest.raises(ValueError, match="group"):
        meter(live).note(message(997602, 997600, 0, b=9))
    with pytest.raises(ValueError, match="applied"):
        meter(live).note(message(997602, 997602, 0))
    m = meter(live)
    m.note(message(997602, 997600, 0))
    with pytest.raises(ValueError, match="group"):
        m.note(message(997604, 997600, 0))
