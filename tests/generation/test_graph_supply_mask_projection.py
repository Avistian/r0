"""An observation surcharge is a local sensitivity, never a new GPU rate."""

import sys
from importlib import import_module
from typing import Any

import pytest


@pytest.fixture
def audit(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setattr(sys, "path", ["scripts", "scripts/mixture366", *sys.path])
    return import_module("graph_supply_audit.mask_projection")


def test_worker_derating_preserves_model_clock_and_each_refused_proposal(audit: Any) -> None:
    base = dict(cpu_s=10.0, service_s=12.0, delivered=10000)
    extra = dict(cpu_s=11.0, service_s=15.0, delivered=10000)
    assert audit.surcharge(base, extra) == 1.25
    assert audit.surcharge(extra, base) == 1.0
    assert audit.surcharge(base, dict(extra, cpu_s=13)) == pytest.approx(1.3)
    for wrong in (
        dict(extra, delivered=9999),
        dict(extra, service_s=0),
        dict(extra, cpu_s=float("nan")),
    ):
        with pytest.raises(ValueError, match="cycle"):
            audit.surcharge(base, wrong)


def test_masked_prices_are_conditional_and_reject_mismatched_training_inventories(
    audit: Any,
) -> None:
    stages = [
        dict(stage=k, recipe=name, tables=v, flops=1000000000 * v, workers=w)
        for k, name, v, w in [
            ("A", "C128M6", 49057200, 53),
            ("B", "C", 822400, 16),
            ("C", "C", 120400, 12),
        ]
    ]
    assert audit.inventory(stages) == (49057200, 822400, 120400)
    for change in (dict(recipe="C128"), dict(tables=49057000), dict(workers=45)):
        with pytest.raises(ValueError, match="inventory"):
            audit.inventory([dict(stages[0], **change), *stages[1:]])


def test_matched_shape_claims_require_every_slot_to_be_present(audit: Any) -> None:
    original = {0: (128, 4), 1: (200, 9)}
    assert audit.matched(original, {0: (128, 4), 1: (201, 9)}) == 1
    with pytest.raises(ValueError, match="slots"):
        audit.matched(original, {0: (128, 4)})
