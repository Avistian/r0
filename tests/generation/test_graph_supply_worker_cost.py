"""An accepted proposal is not necessarily a delivered example."""

import sys
from importlib import import_module
from typing import Any

import pytest


@pytest.fixture
def cost(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setattr(sys, "path", ["scripts", "scripts/mixture366", *sys.path])
    return import_module("graph_supply_audit.worker_cost")


def test_cpu_bound_counts_refusals_and_unused_results_once(cost: Any) -> None:
    row = dict(group="typed", balance="rare", cpu=0.1, slot=1)
    events = [
        dict(
            row, section="attempt", wall=1, status="refused", reason="minority outside rare stratum"
        ),
        dict(row, section="attempt", wall=2, status="accepted"),
        dict(row, section="extra-attempt", wall=4, status="accepted"),
        dict(row, section="extra-attempt", wall=8, status="refused", reason="constant_target"),
        dict(section="live"),
    ]
    total = cost.census(events)
    assert total["all"]["delivered"] == 1
    assert total["rare"]["used_s"] == 2
    assert total["rare"]["undelivered_s"] == 13
    assert total["rare"]["refused_s"] == 9
    assert total["rare"]["surplus_s"] == 4
    assert total["rare"]["imbalance_s"] == 1
    assert total["all"]["constant_s"] == 8
    assert total["all"]["service_s"] == 15
    with pytest.raises(ValueError, match="unaccounted"):
        cost.census([dict(row, section="attempt", wall=1, status="timeout")])
    with pytest.raises(ValueError, match="unaccounted"):
        cost.census([dict(events[0], reason="")])


def test_passing_input_wait_requires_strictly_more_than_95_percent(cost: Any) -> None:
    # 19 delivered, 1 worker, 20 s of service at one requested table/s.
    totals = dict(delivered=19, service_s=20, used_s=11, undelivered_s=9, refused_s=9)
    row = cost.bound(totals, workers=1, target=1)
    assert row["ideal_wait_pct"] == pytest.approx(5)
    assert not row["passes_capacity"]
    assert row["zero_refusal_possible"]
    assert row["minimum_speedup"] == 1
    strict = cost.bound(totals, workers=1, target=2)
    assert strict["zero_refusal_wait_pct"] > 5
    assert not strict["zero_refusal_possible"]
    assert strict["remove_refused_pct"] > 100


def test_resource_sensitivity_never_gives_speedup_credit(cost: Any) -> None:
    observed = cost.envelope.Measurement("linked", "A", 53, 56, 48, 12000, 110, 152, 159, 230)
    lower = cost.resize(observed, 48, 1.1)
    assert lower.workers == 45
    assert lower.cores == 48
    assert lower.ceiling == pytest.approx(159 * 45 / 53 / 1.1)
    assert lower.seconds == observed.seconds
    assert lower.packet_s == observed.packet_s
    assert lower.memory_gib == 48
    for cores, factor in ((41, 0.5), (1, 1), (57, 1.2)):
        with pytest.raises(ValueError, match="unsupported"):
            cost.resize(observed, cores, factor)
