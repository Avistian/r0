"""An explicitly separate, shape-only plan for the second 1M run."""

import sys
from importlib import import_module
from typing import Any

import pytest


@pytest.fixture
def rising(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setattr(sys, "path", ["scripts", "scripts/mixture366", *sys.path])
    return import_module("rehearsal.rising")


def test_both_axes_shift_with_broad_support_and_preserved_anchors(rising: Any) -> None:
    windows = list(rising.windows())
    totals = [sum(w.count for w in windows if w.stage == s) for s in "ABC"]
    assert totals == [900000, 70000, 30000]
    assert len({w.seed for w in windows}) == len(windows)
    assert windows[0].first == rising.campaign.REHEARSAL
    assert {10_000, 50_000, 650_000, 890_000, 981_200, 997_600, 1_000_000} <= {
        w.end - windows[0].first for w in windows
    }
    assert all(a.end == b.first for a, b in zip(windows[:-1], windows[1:], strict=True))
    for stage in "ABC":
        spans = [rising.goal(w) for w in windows if w.stage == stage]
        assert all(
            ax < bx and ay < by for (ax, ay), (bx, by) in zip(spans[:-1], spans[1:], strict=True)
        )
    for size, base in ((1024, [0.0, 0.1, 0.2, 0.7]), (38, [0.0, 0.9, 0.0, 0.1])):
        for target in [1.01, 2.0, 2.8]:
            p = rising.tilt(base, target)
            assert sum(p) == pytest.approx(1.0)
            assert sum(i * x for i, x in enumerate(p)) == pytest.approx(target)
            assert all((x > 0) == (y > 0) for x, y in zip(base, p, strict=True))
        with pytest.raises(ValueError, match="unreachable"):
            rising.tilt(base, size)


@pytest.mark.parametrize("stage", list("ABC"))
def test_rising_shape_replay_covers_every_slot_without_changing_role(
    rising: Any, stage: str
) -> None:
    w = next(w for w in rising.windows() if w.stage == stage)
    c = rising.case(w, 64)
    groups = c.series()
    assert c == rising.case(w, 64)
    assert groups == c.series()
    assert sorted(s for g in groups for s in g.slots) == list(range(w.count))
    assert all(len({bool(c.role(s)[1]) for s in g.slots}) == 1 for g in groups)
    assert all(c.schedule(g).peak_gib <= 72 for g in groups)
    assert c.workers == (61 if stage == "A" else 60)
    original = w.case(recipe="C128M6", balanced=True, measured=True, screened=True)
    assert all(c.role(s) == original.role(s) for s in range(w.count))
    assert c.page_bytes >= max(len(g.slots) * g.rows * (4 * g.width + 8) for g in groups)
    assert len({g.rows for g in groups}) >= 8


@pytest.mark.parametrize(
    ("position", "limit"),
    [
        (0, 160),
        (210000, 160),
        (250000, 256),
        (490000, 512),
        (730000, None),
        (900000, None),
        (970000, None),
    ],
)
def test_early_batches_limit_both_heads_after_shape_selection(
    rising: Any, position: int, limit: int | None
) -> None:
    w = next(w for w in rising.windows() if w.first - rising.campaign.REHEARSAL == position)
    original = rising.variable.Group(128, 6, tuple(range(1025)))
    split = list(rising.partition(w, False, [original]))
    assert list(rising.partition(w, True, [original])) == split
    if limit is None:
        assert split == [original]
    else:
        sizes = [len(g.slots) for g in split]
        assert len(split) == (1025 + limit - 1) // limit
        assert max(sizes) <= limit
        assert min(sizes) >= limit // 2
        assert all((g.rows, g.width) == (128, 6) for g in split)
        assert tuple(s for g in split for s in g.slots) == original.slots
        case = rising.case(w)
        assert max(len(g.slots) for g in case.series()) <= limit


def test_second_run_is_opt_in_and_cannot_debit_the_control(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any
) -> None:
    import os
    import subprocess

    monkeypatch.setattr(sys, "path", ["scripts", "scripts/mixture366", *sys.path])
    old = import_module("rehearsal.budget")
    assert old.LIMIT == 75
    assert old.LEDGER == "rehearsal-1m-reservations.jsonl"
    env = dict(os.environ, R0_REHEARSAL_ARM="rising", PYTHONPATH=os.pathsep.join(sys.path))
    code = """
from rehearsal.rising import VERSION
from rehearsal.next_run import funding,schedule
from rehearsal import budget,launch,plan,live
from graph_supply import session_inventory
assert plan.VERSION==VERSION
from pathlib import Path
import sys
from decimal import Decimal
from math import isclose
assert budget.LIMIT + Decimal("18.05217992") == 150
assert budget.LEDGER=="rehearsal-rising-v4-reservations.jsonl"
assert budget.SEALED["rehearsal-rising-v3"] == (
    "798c2f937ffa6e7f3efaf3cb5810cf8438624b3f337a3491b30ac59a30c226fe"
)
assert budget.SEALED["rehearsal-rising-v2"] == (
    "1f65648d8908d37a170e6f7995f0c2ea0c170494332a64964979b4fe9d697365"
)
assert "rehearsal-rising" in budget.SEALED
assert launch.VOLUME == "r0-rehearsal-rising-3691001-v4"
assert VERSION=="rising-million-v4"
assert plan.COUNTS==(900000,70000,30000)
assert live.OFFSETS==dict(A=0,B=900000,C=970000)
assert plan.TARGET==dict(A=64,B=64,C=64)
assert plan.OPTIMIZER==schedule.RISING_VERSION
assert isclose(live.Meter("A", 0, dict(steps=[100,100], goals=[100,100], peak=.0008,
    windows=[dict(start=0, values=[1,1], batches=[])])).rate(0),.0008)
assert len(list(plan.Layout().windows()))==80
assert "scripts/rehearsal/next_run/clock.py" in launch.PAYLOAD
assert not any("scorecard.py" in k for k in launch.PAYLOAD)
for key in ("A","B","C"):
    w = plan.selected(key)[0]
    case = plan.case(w)
    assert case==plan.Layout().expected_case(w,plan.POLICY)
    assert case!=w.case(**plan.POLICY)
try: budget.reserve(Path(sys.argv[1]),dict(job="control",timeout=600,cores=64))
except ValueError as exc: assert "arm" in str(exc)
else: raise AssertionError("debit without rising identity")
try: funding.reserve(Path(sys.argv[1]),Path(sys.argv[1]),{})
except ValueError as exc: assert "arm" in str(exc)
else: raise AssertionError("offset against the other budget")
"""
    subprocess.run([sys.executable, "-B", "-c", code, str(tmp_path)], env=env, check=True)
    assert not list(tmp_path.iterdir())


def test_pinned_rising_copy_preserves_unbounded_receipt_and_saves_worst(
    rising: Any, tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    import numpy as np
    import torch

    content = import_module("rehearsal.content")
    retain = import_module("rehearsal.next_run.retain")
    pinned = import_module("graph_supply.pinned")
    transport = import_module("graph_supply.transport")
    replay = import_module("graph_supply.input_replay")
    n = rising.demand.context_size(128)
    x = np.arange(512, dtype=np.float32).reshape(2, 128, 2)
    raw = transport.Batch(
        x,
        np.zeros((2, n), dtype=np.float32),
        np.full((2, 128 - n), 1e5, dtype=np.float32),
        tuple(
            dict(address=slot + 9, classes=0, slot=slot, location=0.0, scale=1.0)
            for slot in range(2)
        ),
    )
    raw.labels[1, 0] = -1e9
    sha = replay.digest(raw)

    def setup(*_args: Any, **_kwargs: Any) -> None:
        pass

    def read(*_args: Any) -> Any:
        return raw

    monkeypatch.setattr(transport.Pages, "__init__", setup)
    monkeypatch.setattr(transport.Pages, "read", read)
    loader = content.BoundedPages(None, 0, series=None, unique=content.Unique())
    page = loader.read(None, {"gid": 0})
    with pytest.raises(ValueError, match="unconsumed"):
        loader.read(None, {"gid": 1})
    with pytest.raises(ValueError, match="different staging"):
        loader.prepare(raw.copy())
    copy = pinned.Copy(torch.device("cpu"), prepare=loader.prepare)
    src = pinned.Prepared(copy, page, {"gid": 0})
    assert src.unchanged()
    assert src.sha256 == sha == replay.digest(raw)
    assert src.batch.labels.abs().max().item() == 32
    keys, stats = loader.pending.pop(0)
    assert len(set(keys)) == stats["bounded_tables"] == 2
    proof = loader.worst.save(tmp_path)
    assert proof["batch_sha256"] == sha
    assert retain.restore(tmp_path, proof).labels[0, 0] == -1e9
    with pytest.raises(ValueError, match="repeated|duplicate"):
        loader.prepare(loader.read(None, {"gid": 1}))


def test_replay_checks_effective_rising_rate(monkeypatch: pytest.MonkeyPatch, rising: Any) -> None:
    audit = import_module("rehearsal.dynamics")
    monkeypatch.setattr(audit.budget, "RISING", True)
    identity = dict(plan=dict(inventory_heads=[1000, 1000], steps=1000, stage="A"), peak=8e-4)
    row = dict(count=10, window=10, stepped=True, loss=0.35, grad_norm=0.32, lr=2e-4)
    result = audit.segment([row], identity, False, 0)
    assert result["end_lr"] == 2e-4
    assert result["end_norm"] == 0.32
    assert result["damped_steps"] == 1
    with pytest.raises(ValueError, match="learning rate"):
        audit.segment([dict(row, lr=8e-4)], identity, False, 0)
