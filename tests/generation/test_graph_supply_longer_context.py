"""An extended bulk range increases observed context without reducing feature diversity."""

import sys
from collections import Counter
from dataclasses import replace
from importlib import import_module
from typing import Any

import numpy as np
import pytest


@pytest.fixture
def pool(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setattr(sys, "path", ["scripts", "scripts/mixture366", *sys.path])
    return import_module("graph_supply.variable_pool")


def test_longer_stage_a_bulk_preserves_all_widths_and_both_later_stage_laws(pool: Any) -> None:
    law = pool.variable.size_law
    assert np.array_equal(law.widths("C1024"), law.widths("C"))
    for cap in (25000, 60000):
        assert np.array_equal(law.heights("C1024", cap), law.heights("C", cap))
    p = law.heights("C1024", 4096)
    q = law.heights("C", 4096)
    assert np.all(p[64:] > 0)
    assert p.sum() == pytest.approx(1.0)
    assert p @ np.arange(len(p)) == pytest.approx(575.7, abs=0.1)
    assert np.allclose(p[:192], q[:192])
    assert np.allclose(p[1025:], q[1025:])
    assert p[769:1025].sum() > q[769:1025].sum()
    a, b = (pool.configuration(x) for x in ("contextA", "contextA2"))
    budget = import_module("graph_supply.gpu_budget")
    assert a.seed != b.seed
    assert a.count == b.count == 40000
    assert a.recipe == b.recipe == "C1024"
    assert a.bundle_size == b.bundle_size == 16
    assert b.offset == pool.campaign.start(160000)
    assert a.offset == pool.campaign.start(120000)
    for phase in ("contextA", "contextA2"):
        assert budget.resources(phase)["memory"] == (65536, 65536)
        assert budget.maximum_usd(phase) < 2
    assert [g.slots for g in replace(a, count=400).series()]
    assert a.workers == b.workers == 61


def test_a_longer_worker_assignment_cannot_create_a_fifth_draw(
    pool: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    v = pool.variable
    case = pool.configuration("contextA")
    slots = tuple(i for i in range(200) if case.role(i)[2] == "rare")[:17]
    group = v.Group(512, 12, slots[::-1])
    tasks = list(case.bundles(group))
    assert [b.slots for b in tasks] == [slots[:16], slots[16:]]
    before = pool.configuration("ramC2")
    assert list(before.bundles(group)) == list(v.bundles(group))
    calls: list[dict[str, Any]] = []

    def fake(self: Any, job: Any, *, width: int) -> tuple[Any, dict[str, Any]]:
        if len(calls) == 2:
            return None, dict(**vars(job), status="refused", reason="deliberate")
        return job.slot, dict(**vars(job), status="accepted")

    monkeypatch.setattr(v.reuse.Producer, "__call__", fake)
    for bundle in tasks:
        done = v.make(bundle, count=case.count, offset=case.offset, emit=calls.append)
        assert tuple(done) == bundle.slots
    assert calls[2]["reason"] == "deliberate"
    assert "part" not in calls[3]
    assert [r.get("part", 0) for r in calls[3:11]] == [0, 1, 2, 3, 0, 1, 2, 3]
    origins = Counter(r.get("origin", r["address"]) for r in calls if r["status"] == "accepted")
    assert sorted(origins.values()) == [1, 2, 2, 4, 4, 4]
    assert len({r["address"] for r in calls}) == len(calls)
    with pytest.raises(ValueError, match="draw count"):
        v.make(group, count=case.count, offset=case.offset, emit=calls.append)
    ordinary = next(i for i in range(200) if case.role(i)[2] == "other")
    with pytest.raises(ValueError, match="incompatible"):
        v.make(
            v.Group(512, 12, (*slots[:12], ordinary)),
            count=case.count,
            offset=case.offset,
            emit=calls.append,
        )
