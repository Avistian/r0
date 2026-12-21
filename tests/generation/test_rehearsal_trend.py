"""The live readout may be ahead of the fully audited curve but never of the learner."""

import json
import sys
from importlib import import_module
from pathlib import Path
from typing import Any

import pytest


@pytest.fixture
def trend(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setattr(sys, "path", ["scripts", *sys.path])
    return import_module("rehearsal.trend")


def point(path: Path, value: float, panel: str = "same") -> None:
    data = dict(
        context_cap=4096,
        splits=2,
        queries=128,
        datasets=48,
        panel=panel,
        scope="A",
        loss=value,
        by_task={t: dict(relative_loss=value) for t in ("binary", "multiclass", "regression")},
    )
    path.mkdir()
    (path / "A.json").write_text(json.dumps(dict(scores=data)))


def test_partial_local_curve_labels_the_actual_checkpoints(trend: Any, tmp_path: Path) -> None:
    rows = [
        (0, tmp_path / "init"),
        (10000, tmp_path / "a"),
        (50000, tmp_path / "b"),
        (90000, tmp_path / "c"),
    ]
    for (_, folder), val in zip(rows, [1.5, 0.87, 0.89, 0.81], strict=True):
        point(folder, val)
    text = trend.render([rows[0], *rows[2:]])
    assert "90,000" in text
    assert "50,000" in text
    assert "10,000" not in text
    assert "0.8100" in text
    assert "0.8900" in text
    assert "−0.0800" in text
    assert "+0.0200" in trend.render(rows[:3])
    assert "pending" in trend.render(rows[:1])


def test_trend_refuses_other_panels_or_clock_reversal(trend: Any, tmp_path: Path) -> None:
    point(tmp_path / "a", 0.9)
    point(tmp_path / "b", 0.8, "changed")
    with pytest.raises(ValueError, match="panel"):
        trend.render([(0, tmp_path / "a"), (10000, tmp_path / "b")])
    with pytest.raises(ValueError, match="order"):
        trend.render([(10000, tmp_path / "a"), (10000, tmp_path / "a")])


def test_same_clock_live_view_holds_back_unmatched_scores(trend: Any, tmp_path: Path) -> None:
    base = tmp_path / "base"
    base.mkdir()
    (base / "curve").mkdir()
    point(base / "initial", 1.4)
    point(base / "curve" / "A-0010000", 0.9)
    point(base / "curve" / "B-0010000", 0.8)
    rows = [(0, tmp_path / "init"), (10000, tmp_path / "a"), (900000, tmp_path / "b")]
    for item, y in zip(rows, [1.4, 0.87, 0.49], strict=True):
        point(item[1], y)
    for path in [base / "initial" / "A.json", tmp_path / "init" / "A.json"]:
        path.write_text(json.dumps({**json.loads(path.read_text()), "weights": "equal"}))
    assert "pending" in trend.matched(rows[:1], base)
    text = trend.matched(rows, base)
    assert "10,000" in text
    assert "900,000" not in text
    assert "−0.03000" in text
    point(tmp_path / "c", 0.2, panel="wrong")
    with pytest.raises(ValueError, match="panel"):
        trend.matched([*rows, (991200, tmp_path / "c")], base)
    path = base / "initial" / "A.json"
    path.write_text(json.dumps({**json.loads(path.read_text()), "weights": "changed"}))
    with pytest.raises(ValueError, match="initial"):
        trend.matched(rows, base)
