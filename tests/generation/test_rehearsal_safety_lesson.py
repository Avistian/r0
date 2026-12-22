"""Keep the offline alarm replay independent of the trainer and honest about missing data."""

import sys
from importlib import import_module
from typing import Any

import pytest


@pytest.fixture
def lesson(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setattr(sys, "path", ["docs/verification/rehearsal/rising", *sys.path])
    return import_module("safety_lesson")


def events() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for step in range(1, 25):
        rows.append(
            dict(
                section="update",
                classification=False,
                stepped=False,
                count=1,
                loss=0.1,
                window=1,
                grad_norm=None,
            )
        )
        flag = step in (21, 23)
        rows.append(
            dict(
                section="update",
                classification=False,
                stepped=True,
                count=3,
                loss=0.5,
                window=4,
                lr=1e-4,
                grad_norm=2.0 if flag else 0.2,
                reg_step=step,
                loss_spike=False,
                gradient_spike=flag,
            )
        )
    return rows


def test_replay_weights_each_table_and_does_not_update_on_alarm(lesson: Any) -> None:
    result = lesson.replay(events())
    assert len(result) == 24
    assert result[0]["loss"] == pytest.approx(0.4)
    assert result[19]["norm_limit"] is None
    assert result[20]["norm_limit"] == pytest.approx(1.0)
    assert result[21]["loss_limit"] == pytest.approx(0.8)
    assert result[23]["norm_limit"] == pytest.approx(1.0)
    assert result[-1]["tables"] == 96
    assert sum(r["alert"] for r in result) == 2


def test_stop_event_is_visible_but_never_counted_as_an_update(lesson: Any) -> None:
    rows = lesson.replay(events())
    reason = "Stop repeated regression loss or gradient spikes"
    final = lesson.blocked(rows, reason, 5)
    assert final["loss"] is final["norm"] is None
    assert final["tables"] == 96
    info = " step=25 loss=0.4 loss_limit=0.8 norm=1.5 norm_limit=1"
    final = lesson.blocked(rows, reason + info, 5)
    assert final["alert"]
    assert final["loss"] == 0.4
    assert final["norm"] == 1.5
    assert final["batch"] == 5
    assert final["tables"] == 96
    assert final["lr"] is None
    for bad in ("step=26", "loss_limit=0.9", "norm=0.5", "norm_limit=1.5"):
        field = bad.split("=")[0]
        changed = " ".join(bad if s.startswith(field + "=") else s for s in (reason + info).split())
        with pytest.raises(ValueError, match="stop|alarm"):
            lesson.blocked(rows, changed, 5)
    with pytest.raises(ValueError, match="stop"):
        lesson.blocked(rows[:22], reason, 5)


def test_refuse_tampering_or_unfinished_accumulation(lesson: Any) -> None:
    rows = events()
    for change in (dict(gradient_spike=True), dict(reg_step=30), dict(window=5), dict(lr=0)):
        with pytest.raises(ValueError, match="regression step|accumulation"):
            lesson.replay([*rows[:-1], dict(rows[-1], **change)])
    with pytest.raises(ValueError, match="incomplete"):
        lesson.replay(rows[:-1])


def test_final_pending_groups_do_not_advance_the_regression_clock(lesson: Any) -> None:
    rows = events()
    tail = [dict(rows[0], count=31, window=31), dict(rows[0], count=30, window=61)]
    assert lesson.replay(rows + tail, buffered=61) == lesson.replay(rows)
    with pytest.raises(ValueError, match="incomplete"):
        lesson.replay(rows + tail, buffered=89)
