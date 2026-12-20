"""Audit receipt-linked contexts before comparing the synthetic populations."""

import hashlib
import json
import sys
from importlib import import_module
from pathlib import Path
from typing import Any

import numpy as np
import pytest


@pytest.fixture
def cycle(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setattr(sys, "path", ["scripts", "scripts/mixture366", *sys.path])
    return import_module("graph_supply_audit.quality_cycle")


def test_support_receipt_rejects_replaced_files_swapped_slots_and_query_rows(
    tmp_path: Path, cycle: Any
) -> None:
    path = tmp_path / "support-3.npz"
    entries = {5: dict(width=1, classes=2, rows=128, categories=0)}

    def save(n: int = 96) -> dict[str, Any]:
        np.savez(
            path,
            slots=[5],
            classes=[2],
            levels=[[0]],
            values=np.ones((1, n, 1)),
            targets=np.arange(n)[None, :] % 2,
        )
        return dict(
            gid=3,
            tables=1,
            input_sha256="ABC",
            context_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        )

    record = save()
    batch = dict(slots=[5], input_sha256="ABC")
    assert [r[0] for r in cycle.samples(tmp_path, record, batch, entries)] == [5]
    with pytest.raises(ValueError, match="receipt"):
        list(cycle.samples(tmp_path, record, dict(batch, input_sha256="QQ"), entries))
    with pytest.raises(ValueError, match="order"):
        list(cycle.samples(tmp_path, record, dict(batch, slots=[14]), entries))
    other = save(128)
    with pytest.raises(ValueError, match="digest"):
        list(cycle.samples(tmp_path, record, batch, entries))
    with pytest.raises(ValueError, match="support"):
        list(cycle.samples(tmp_path, other, batch, entries))


def test_count_undefined_and_measurable_cases_without_leaking_controls(cycle: Any) -> None:
    sample = dict(
        both_useful=True,
        both_hard=False,
        simple=False,
        two_level=False,
        missing=True,
        categorical=4,
        columns=10,
        active=8,
        active_categories=3,
        reduction=0.6,
        undefined=0,
        check=0.1,
        null=-0.2,
        imbalanced=False,
    )
    absent = dict(sample, both_useful=False, reduction=None, undefined=3, check=None, null=None)
    summary = cycle.stats([sample, absent])
    assert summary["tables"] == 2
    assert summary["useful"] == 1
    assert summary["undefined_parts"] == 3
    assert summary["check_valid"] == 1
    assert summary["null_valid"] == 1
    assert summary["check_median"] == 0.1
    assert summary["null_median"] == -0.2
    json.dumps(summary, allow_nan=False)
