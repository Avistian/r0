"""Verify live optimizer receipts independently of GPU bookkeeping."""

import sys
from importlib import import_module
from types import SimpleNamespace
from typing import Any

import pytest


@pytest.fixture
def evidence(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setattr(sys, "path", ["scripts", "scripts/mixture366", *sys.path])
    return import_module("rehearsal.next_run.evidence")


def history() -> tuple[Any, dict[int, Any], list[dict[str, Any]]]:
    slots = [(0,), (1,), (2, 3)]
    groups = [SimpleNamespace(rows=140 + i, width=5, slots=s) for i, s in enumerate(slots)]
    series = SimpleNamespace(groups=groups, limits=(1, 2, 3), total=4)
    accepted = {
        s: dict(gid=i, classes=2 if s < 2 else 0, slot=s)
        for i, group in enumerate(slots)
        for s in group
    }
    data = [
        dict(
            phase=i,
            gid=i,
            rows=140 + i,
            width=5,
            slots=list(group),
            addresses=list(group),
            input_sha256=str(i) * 64,
            features=[str(j) * 64 for j in group],
            count=len(group),
            classification=i < 2,
            stepped=i > 0,
            applied=(0, 2, 4)[i],
            optimizer_step=int(i > 0),
            pinned=True,
            loss=0.5,
            grad_norm=1 if i > 0 else None,
            window=(1, 2, 2)[i],
            learning_rate=1e-7 if i > 0 else None,
            peak_gib=71,
        )
        for i, group in enumerate(slots)
    ]
    return series, accepted, data


def test_audit_reconstructs_both_specialist_clocks_and_delivery_order(evidence: Any) -> None:
    series, accepted, valid = history()
    counts = evidence.reconcile(series, accepted, valid)
    assert counts["updates"] == 2
    assert counts["classification"] == 2
    assert counts["regression"] == 2
    assert counts["fill"] == 1
    assert counts["mean_rows"] == 141.25
    assert counts["mean_width"] == 5
    assert counts["phase_rows"] == [140, 141, 142]


def test_refuse_incomplete_changed_or_reused_diagnostic_evidence(evidence: Any) -> None:
    series, accepted, rows = history()
    for change in (
        {"pinned": False},
        {"input_sha256": "a"},
        {"count": 3},
        {"addresses": [2, 1]},
        {"addresses": [3, 2]},
        {"phase": 1},
        {"classification": True},
        {"features": ["0" * 64, "3" * 64]},
        {"peak_gib": 72.001},
        {"optimizer_step": 2},
        {"window": 1},
        {"stepped": False},
        {"learning_rate": 2e-7},
        {"applied": 3},
        {"grad_norm": float("inf")},
        {"loss": float("nan")},
    ):
        with pytest.raises(ValueError, match="diagnostic"):
            evidence.reconcile(series, accepted, [*rows[:2], dict(rows[2], **change)])
    for orders in (rows[:-1], [rows[0], rows[0], rows[2]], list(reversed(rows))):
        with pytest.raises(ValueError, match="diagnostic"):
            evidence.reconcile(series, accepted, orders)


def test_pairing_uses_consumed_feature_and_label_bytes_separately_from_order(evidence: Any) -> None:
    _, _, rows = history()
    before = evidence.identity(rows)
    after = evidence.identity(list(reversed(rows)))
    assert before["input_set"] == after["input_set"]
    assert before["input_order"] != after["input_order"]
    assert before["feature_set"] == after["feature_set"]
    labels = evidence.identity([rows[0], rows[1], dict(rows[2], input_sha256="b" * 64)])
    assert labels["feature_set"] == before["feature_set"]
    assert labels["input_set"] != before["input_set"]
    changed = evidence.identity([rows[0], rows[1], dict(rows[2], features=["e" * 64, "f" * 64])])
    assert changed["feature_set"] != before["feature_set"]
