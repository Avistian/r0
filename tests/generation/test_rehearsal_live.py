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


def test_long_review_is_progress_without_granting_a_checkpoint(live: Any) -> None:
    m = meter(live)
    m.goals = [2, 4]
    m.note(message(997602, 997600, 0))
    m.note(message(997604, 997602, 1, norm="0.14"))
    assert not m.note("stage=B cursor=6 section=synthetic event={}")
    assert m.total == 997604
    assert m.note(
        'stage=C cursor=6 section=synthetic event={"scores": '
        '{"binary": 0.4, "multiclass": 0.3, "regression": 0.6}}'
    )
    assert m.total == m.applied == 997606
    assert m.saved == 997600
    assert m.note("stage=validation scope=C datasets=12 seconds=65.873")
    assert "12/48" in m.status
    assert "66 s" in m.status
    assert not m.note("stage=validation scope=C datasets=52 seconds=70.000")
    assert m.saved == 997600
    m.note("stage=C cursor=6 section=halt event={}")
    assert m.saved == 997600
    assert m.status == "Worker stopped"


def test_final_review_requires_the_measured_prefix(live: Any) -> None:
    m = meter(live)
    m.goals = [2, 4]
    assert not m.note(
        'stage=C cursor=6 section=synthetic event={"scores": '
        '{"binary": 0.4, "multiclass": 0.3, "regression": 0.6}}'
    )
    assert m.applied == 997600
    assert not m.note("stage=validation scope=C datasets=1 seconds=nan")
    assert m.note("stage=validation scope=fast datasets=4 seconds=1.5")
    assert "4/9" in m.status


def test_progress_distinguishes_scheduled_and_applied_rates(live: Any) -> None:
    m = meter(live)
    m.note(message(997602, 997602, 0, norm="0.32") + " applied_lr=1.5e-6")
    page = m.training()
    assert "Scheduled Muon learning rate" in page
    assert "Last applied learning rate" in page
    assert "1.5e-06" in page
    assert "0.3200" in page


def test_exact_console_retransmits_do_not_change_either_clock(live: Any) -> None:
    m = meter(live)
    first = message(997602, 997600, 0)
    second = message(997604, 997602, 1, norm="0.14")
    saved = (
        "stage=checkpoint stage_name=C committed=6 processed_tables=997606/1000000 "
        "progress_pct=99.76 optimizer_tables=997606"
    )
    last = message(997606, 997606, 2, norm="0.17")
    for notice in [first, second, first, second, saved, last]:
        m.note(notice + "\n")
    m.note("stage=download verified_cursor=6")
    page = m.training()
    for notice in [saved, first, second, last]:
        assert not m.note(notice)
    assert m.total == m.saved == m.applied == 997606
    assert m.shown == [2, 4]
    assert [len(v) for v in m.sample] == [1, 2]
    assert m.status == "Checkpoint downloaded"
    assert m.training() == page


def test_retransmission_with_changed_content_still_fails(live: Any) -> None:
    m = meter(live)
    first = message(997602, 997600, 0)
    m.note(first)
    with pytest.raises(ValueError, match="group"):
        m.note(first.replace("loss=0.25", "loss=0.51"))
    with pytest.raises(ValueError, match="clock"):
        m.note(message(997601, 997600, 0))


def test_separate_review_is_pending_after_download(live: Any) -> None:
    m = meter(live)
    notice = "stage=download verified_cursor=0 sha256=" + "f" * 64 + " development=offline"
    assert m.note(notice)
    assert m.status == "Checkpoint downloaded · separate review pending"
    assert m.saved == m.applied == 997600
    with pytest.raises(ValueError, match="different downloaded"):
        m.note(notice.replace("cursor=0", "cursor=2"))
