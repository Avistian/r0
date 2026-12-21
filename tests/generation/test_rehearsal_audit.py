"""Independent reconciliation of delivery, input timing and optimizer receipts."""

import sys
from importlib import import_module
from typing import Any

import pytest


@pytest.fixture
def audit(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setattr(sys, "path", ["scripts", "scripts/mixture366", *sys.path])
    return import_module("rehearsal.audit")


def test_draw_counts_require_one_to_one_receipts(audit: Any) -> None:
    record = dict(
        address=22,
        slot=3,
        group="typed",
        classes=2,
        balance="rare",
        rows=129,
        width=16,
        part=1,
        origin=11,
    )
    assert audit.lineage(record) == (22, 11, 1)
    for wrong in (dict(part=4), dict(group="equal"), dict(origin=25), dict(part=0)):
        with pytest.raises(ValueError, match="invalid"):
            audit.lineage(dict(record, **wrong))


def test_hardware_report_uses_an_exposed_wait_clock(audit: Any) -> None:
    records = [
        dict(
            count=2,
            model_s=1.0,
            train_s=1.0,
            input_s=0.03,
            transfer_s=0.02,
            wait_s=0.05,
            peak_gib=12,
            reserved_gib=14,
        ),
        dict(
            count=1,
            model_s=2.0,
            train_s=103.0,
            input_s=0.2,
            transfer_s=0.05,
            wait_s=0.25,
            peak_gib=10,
            reserved_gib=15,
        ),
    ]
    report = audit.hardware(records, 312e12)
    assert report["tables"] == 3
    assert report["wait_fraction"] == pytest.approx(0.3 / 3.3)
    assert report["input_p100_s"] == pytest.approx(0.2)
    assert report["max_allocated_gib"] == 12
    assert report["compute_mfu"] == pytest.approx(1 / 3)
    assert report["active_mfu"] == pytest.approx(1 / 3.3)
    assert report["input_over_100ms"] == 1
