"""Independent replay should reject gaps, sibling leakage and convenient denominators."""

import sys
from importlib import import_module
from typing import Any

import pytest


@pytest.fixture
def delivery(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setattr(sys, "path", ["scripts", "scripts/mixture366", *sys.path])
    return import_module("rehearsal.delivery")


def test_no_tail_can_run_before_its_full_parent(delivery: Any) -> None:
    spans = [
        dict(stage="A", cursor=0, tables=10000, parents=[], windows=1),
        dict(stage="A", cursor=10000, tables=40000, parents=["first"], windows=1),
    ]
    outputs = ["first", "second"]
    assert delivery.progress(spans, outputs) == 50000
    with pytest.raises(ValueError, match="incomplete"):
        delivery.progress(spans, outputs, complete=True)
    for wrong in (dict(cursor=0), dict(parents=["stale"]), dict(stage="B"), dict(tables=39999)):
        with pytest.raises(ValueError, match="unexpected"):
            delivery.progress([spans[0], {**spans[1], **wrong}], outputs)


def test_claim_all_thirty_five_windows_once(delivery: Any) -> None:
    spans: list[dict[str, Any]] = []
    hashes: list[str] = []
    prev: dict[str, str] = {}
    for w in delivery.plan.Layout().windows():
        spans.append(
            dict(
                stage=w.stage,
                cursor=w.first - delivery.plan.selected(w.stage)[0].first,
                tables=w.count,
                parents=list(prev.values()),
                windows=1,
            )
        )
        hashes.append(str(w.index))
        prev[w.stage] = hashes[-1]
    assert delivery.progress(spans, hashes, complete=True) == 1_000_000
    spans[-1]["parents"] = spans[-1]["parents"][1:]
    with pytest.raises(ValueError, match="parent"):
        delivery.progress(spans, hashes, complete=True)


def test_draws_share_one_binary_fit_within_one_batch(delivery: Any) -> None:
    a = dict(origin=42, address=42, group="typed", gid=8, classes=2, part=0)
    b = dict(a, address=87, part=1)
    good = {42: a, 87: b}
    visited: set[int] = set()
    delivery.audit.once(visited, good)
    assert visited == {42, 87}
    with pytest.raises(ValueError, match="repeated"):
        delivery.audit.once(visited, good)
    for change in (dict(group="equal"), dict(gid=7), dict(classes=4)):
        with pytest.raises(ValueError, match="sibling"):
            delivery.audit.once(set(), {42: {**a, **change}, 87: b})


def test_queue_reserve_cannot_fix_mean_capacity(delivery: Any) -> None:
    # 60 worker-seconds across six workers need at least ten seconds.
    result = delivery.supply(60.0, 6, 8.0, 100)
    assert result["wait_floor"] == pytest.approx(0.20)
    assert result["capacity_tps"] == pytest.approx(10)
    assert result["learner_tps"] == pytest.approx(12.5)
    assert delivery.supply(60.0, 6, 16.0, 100)["wait_floor"] == 0.0
    with pytest.raises(ValueError, match="invalid supply"):
        delivery.supply(0.0, 6, 8.0, 100)
