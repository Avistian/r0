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


@pytest.mark.parametrize("source", ["equal", "native"])
@pytest.mark.parametrize(("classes", "outcome"), [(0, "two_level"), (2, "simple"), (3, "retained")])
def test_real_dispatch_screen_is_optional_and_inspects_only_accepted_support(
    monkeypatch: pytest.MonkeyPatch, study: Any, source: str, classes: int, outcome: str
) -> None:
    from types import SimpleNamespace

    plan = study.plan
    y = (np.arange(512) % 2).astype(np.int64 if classes else np.float32)
    x = np.repeat(y[:, None], 2, axis=1).astype(np.float32)
    y[384:] = 1 - y[384:] if classes else 3
    job = plan.Job(4, source, classes, 512, 502)

    def accepted(*args: Any, stats: Any, **kwargs: Any) -> None:
        stats["oob"] = "accepted"

    def draw(q: Any, **kwargs: Any) -> Any:
        kwargs["screen"](x, y)
        return SimpleNamespace(x=x, y=y, nodes=1, disjoint_graphs=1)

    def equal_raw(q: Any) -> Any:
        return x, y, (0, 0)

    def levels(job: Any, width: int) -> tuple[int, int]:
        return 0, 0

    def pack(*args: Any) -> SimpleNamespace:
        return SimpleNamespace(values=x)

    monkeypatch.setattr(plan.equal, "raw", equal_raw)
    monkeypatch.setattr(plan, "levels", levels)
    monkeypatch.setattr(plan.source, "screen", accepted)
    monkeypatch.setattr(plan.source, "prepare", pack)
    old, raw = plan.produce(job, width=2, sample=draw)
    assert old is not None
    assert "screen" not in raw
    item, rec = plan.produce(job, width=2, sample=draw, screened=True)
    assert study.outcome(rec) == outcome
    assert rec["raw_status"] == "accepted"
    assert (item is not None) == (classes == 3)
    if classes == 2:
        assert rec["confirmation"] is True

    def refuse(*args: Any, **kwargs: Any) -> None:
        raise plan.graph.Refused("insufficient signal")

    monkeypatch.setattr(plan.source, "prepare", refuse)
    item, rec = plan.produce(job, width=2, sample=draw, screened=True)
    assert item is None
    assert study.outcome(rec) == "raw"
    assert rec["reason"] == "insufficient signal"


def test_reject_shortcut_check_outside_masked_dimensions(study: Any) -> None:
    for n in (64, 4097):
        with pytest.raises(ValueError, match="support screen"):
            study.plan.produce(study.plan.Job(2, "native", 2, n, 99), width=2, screened=True)
