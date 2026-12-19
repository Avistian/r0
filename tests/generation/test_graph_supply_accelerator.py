"""An accelerator verdict needs real steps, clocks, BF16 and physical resources."""

import sys
from importlib import import_module
from typing import Any

import pytest


@pytest.fixture
def audit(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setattr(sys, "path", ["scripts", "scripts/mixture366", *sys.path])
    return import_module("graph_supply_audit.accelerator")


def test_update_audit_rejects_recompute_flops_and_premature_clocks(audit: Any) -> None:
    demand = import_module("graph_supply.demand")
    n = 4096
    f = 3 * demand.forward_flops(n, 512, 3072, True)
    items = [
        dict(count=1, classification=True, step=i, loss=0.33, grad_norm=2.7, seconds=0.625)
        for i in [3, 4]
    ]
    stats = dict(
        tables=2,
        classification=2,
        regression=0,
        seconds=1.28,
        flops=2 * f,
        mfu=2 * f / (312e12 * 1.28),
        tables_per_second=2 / 1.28,
    )
    audit.clock(items, stats, n, first=3)
    for problem in (
        dict(mfu=stats["mfu"] * 1.4),
        dict(flops=f * 4),
        dict(tables=4),
        dict(seconds=0.68),
    ):
        with pytest.raises(ValueError, match="clock"):
            audit.clock(items, stats | problem, n, first=3)
    for corrupt in (dict(grad_norm=float("nan")), dict(step=3), dict(count=2), dict(seconds=2)):
        with pytest.raises(ValueError, match="clock"):
            audit.clock([items[0], items[1] | corrupt], stats, n, first=3)


def test_update_wait_includes_cpu_block_and_all_transfer(audit: Any) -> None:
    rows = [
        dict(finished=12.0, input_s=0.03, transfer_s=0.05, wait_s=0.08, train_s=0.92),
        dict(finished=13.0, input_s=0.02, transfer_s=0.04, wait_s=0.06, train_s=0.94),
    ]
    result = dict(
        seconds=2.0,
        wait_fraction=0.07,
        input_s=0.05,
        transfer_s=0.09,
        wait_s=0.14,
        wait_passed=False,
    )
    audit.verify_wait(11.0, rows, result)
    for corrupt in (
        dict(wait_fraction=0.025),
        dict(wait_passed=True),
        dict(input_s=0.14),
        dict(seconds=1.86),
    ):
        with pytest.raises(ValueError, match="wait"):
            audit.verify_wait(11.0, rows, result | corrupt)
    with pytest.raises(ValueError, match="wait"):
        audit.verify_wait(11.0, [rows[0], rows[1] | dict(transfer_s=0.01)], result)
