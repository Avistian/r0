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


@pytest.mark.parametrize("measured", [False, True])
def test_training_window_commits_to_the_screen_across_normal_and_speculative_calls(
    monkeypatch: pytest.MonkeyPatch, study: Any, measured: bool
) -> None:
    from dataclasses import asdict, replace
    from types import SimpleNamespace
    from unittest.mock import Mock

    windows = import_module("graph_supply.curriculum")
    pool = windows.variable_pool
    audit = import_module("graph_supply_audit.curriculum")
    layout = windows.Layout((49_057_200, 822_400, 120_400), 3670001)
    w = next(layout.windows())
    case = w.case(recipe="C128M6", screened=True, measured=measured)
    base = w.case(recipe="C128M6", measured=measured)
    assert case.series() == base.series()
    assert case.page_bytes == base.page_bytes
    assert asdict(case)["quality_version"] == study.VERSION
    with pytest.raises(ValueError, match="support screen"):
        replace(case, quality_version="guessed")
    with pytest.raises(ValueError, match="support screen"):
        w.case(recipe="C128", screened=True)
    with pytest.raises(ValueError, match="support screen"):
        w.case(recipe="C128M6", screened=1)
    masked = audit.measure(w, recipe="C128M6", screened=True, measured=measured)
    original = audit.measure(w, recipe="C128M6", measured=measured)
    assert masked.pop("shape_sha256") != original.pop("shape_sha256")
    assert masked == original
    later = layout.at(49_057_200)
    assert later.case(recipe="C128M6", balanced=True, screened=True) == later.case(
        recipe="C128M6", balanced=True
    )

    slot = next(s for s in range(200) if case.role(s)[0] == "equal" and case.role(s)[1] > 2)
    task = SimpleNamespace(bundle=pool.variable.Group(128, 256, (slot,)))

    def refuse(q: Any) -> None:
        raise study.plan.graph.Refused("controlled rejection")

    monkeypatch.setattr(study.plan.equal, "raw", refuse)
    row, data = pool.speculative.Probe(task, 0).execute(case)
    assert data is None
    assert study.outcome(row) == "raw"
    assert row["reason"] == "controlled rejection"

    # A worker must release the rejected fit and advance this slot's address.
    worker = pool.variable_worker
    pipe = Mock()
    monkeypatch.setattr(worker.signal, "alarm", Mock())
    calls: list[tuple[int, bool, bool]] = []

    def mock_producer(job: Any, *, width: int, **kw: Any) -> Any:
        calls.append((job.address, kw["screened"], kw["observe"]))
        result = SimpleNamespace(location=0, scale=1) if len(calls) > 1 else None
        return result, dict(
            status="accepted" if result else "refused",
            slot=slot,
            address=job.address,
            classes=job.classes,
        )

    monkeypatch.setattr(pool.plan, "produce", mock_producer)
    records = worker.generate(pipe, case, task, Mock(), pool.variable.make)
    assert len(records) == 1
    assert pipe.send.call_count == 2
    assert [entry[1:] for entry in calls] == [(True, True), (True, True)]
    assert calls[0][0] != calls[1][0]
    assert records[0]["address"] == calls[1][0]
