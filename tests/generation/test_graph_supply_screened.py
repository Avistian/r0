"""An inline quality decision always follows the unmodified sampling decision."""

import sys
from importlib import import_module
from typing import Any

import numpy as np
import pytest


@pytest.fixture
def study(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setattr(
        sys,
        "path",
        ["scripts", "scripts/mixture366", "docs/verification/issue367/tabicl", *sys.path],
    )
    return import_module("graph_supply_audit.screened")


@pytest.mark.parametrize(
    ("classes", "expected"), [(0, "two_level"), (2, "simple"), (3, "retained")]
)
def test_shortcuts_leave_the_original_worker_status_visible(
    monkeypatch: pytest.MonkeyPatch, study: Any, classes: int, expected: str
) -> None:
    x = np.arange(4096, dtype=np.float32)[:, None] % 2
    y = x[:, 0].copy()
    y[3072:] = 1 - y[3072:]
    if not classes:
        y[3072:] = 3
    job = study.plan.Job(44, "native", classes, len(y), 330)

    def prepare(*args: Any) -> object:
        return object()

    def raw(job: Any, **kw: Any) -> tuple[Any, dict[str, Any]]:
        item = study.source.prepare(x, y, (0,), classes, 3072)
        return item, dict(classes=classes, status="accepted", oob="accepted")

    monkeypatch.setattr(study.plan, "produce", raw)
    monkeypatch.setattr(study.source, "prepare", prepare)
    with study.study():
        item, row = study.plan.produce(job)
        assert study.outcome(row) == expected
        assert (item is not None) == (expected == "retained")
        assert row["raw_status"] == "accepted"
        if item is None:
            assert row["reason"] == "screen_" + expected
            assert row["status"] == "refused"
            assert row["oob"] == "accepted"
            with pytest.raises(ValueError, match="selection change"):
                study.outcome(dict(row, reason="unpredictable"))
    assert study.plan.produce is raw
    assert study.source.prepare is prepare


def test_rejected_proposal_never_gets_a_second_chance(
    monkeypatch: pytest.MonkeyPatch, study: Any
) -> None:
    def failed(job: Any) -> tuple[None, dict[str, Any]]:
        return None, dict(classes=job.classes, status="refused", reason="ineligible")

    monkeypatch.setattr(study.plan, "produce", failed)
    with study.study():
        item, row = study.plan.produce(study.plan.Job(0, "typed", 2, 256, 40))
    assert item is None
    assert study.outcome(row) == "raw"
    assert row["reason"] == "ineligible"
    with pytest.raises(ValueError, match="refusal"):
        study.outcome(dict(row, screen="retained"))
    with pytest.raises(ValueError, match="unknown"):
        study.outcome(dict(row, quality_version="other"))
