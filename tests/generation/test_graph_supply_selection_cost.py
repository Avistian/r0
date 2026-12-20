"""Do not credit a cleaned-up distribution with unadjusted CPU rates."""

import sys
from importlib import import_module
from typing import Any

import pytest


@pytest.fixture
def study(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setattr(sys, "path", ["scripts", "scripts/mixture366", *sys.path])
    return import_module("graph_supply_audit.selection_cost")


def case() -> dict[str, Any]:
    return dict(
        base_cpu_s=100,
        checks_cpu_s=2,
        redraw_cpu_s=8,
        extra_cpu_fraction=0.1,
        trace="abc",
        control="old",
        new_proposals=6,
        refused=3,
        simple=1,
        two_level=0,
        retained=2,
        before_equal=650,
        after_equal=650,
        before_graphs=7400,
        before_additional=1950,
        after_graphs=7402,
        after_additional=1948,
    )


def test_separate_check_and_redraw_time_is_charged_once(study: Any) -> None:
    record = case()
    assert study.adjustment(
        record, trace="abc", cpu=100, control="old", flagged=2
    ) == pytest.approx(1.1)
    for bad in (
        dict(trace="wrong"),
        dict(control="other"),
        dict(retained=3),
        dict(checks_cpu_s=-0.1),
        dict(new_proposals=5),
        dict(extra_cpu_fraction=0),
        dict(after_graphs=7405),
        dict(before_equal=642),
        dict(base_cpu_s=90),
    ):
        with pytest.raises(ValueError, match="replacement"):
            study.adjustment({**record, **bad}, trace="abc", cpu=100, control="old", flagged=2)


def test_claim_at_five_percent_is_insufficient(study: Any) -> None:
    assert not study.capacity(95, 100)["mean_possible"]
    assert study.capacity(95.01, 100)["mean_possible"]
    assert study.capacity(70, 100)["wait_floor_pct"] == pytest.approx(30)
    assert study.capacity(200, 100)["wait_floor_pct"] == 0
    with pytest.raises(ValueError, match="rate"):
        study.capacity(100, 0)
