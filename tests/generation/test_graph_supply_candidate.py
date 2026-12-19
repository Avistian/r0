"""Shorter Stage A candidates must keep shape coverage and the same frozen tasks."""

import sys
from collections import Counter
from importlib import import_module
from typing import Any

import numpy as np
import pytest


@pytest.fixture
def candidate(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setattr(sys, "path", ["scripts", "scripts/mixture366", *sys.path])
    return import_module("graph_supply.candidate")


@pytest.mark.parametrize(("recipe", "mean_n", "mean_f"), [("C", 502, 29.0), ("D", 421, 24.7)])
def test_candidates_have_continuous_support_and_keep_long_stages(
    candidate: Any, recipe: str, mean_n: int, mean_f: float
) -> None:
    law = import_module("graph_supply.size_law")
    p, q = law.heights(recipe, 4096), law.widths(recipe)
    assert np.all(p[:64] == 0)
    assert np.all(p[64:] > 0)
    assert p.sum() == pytest.approx(1)
    assert np.all(q[1:] > 0)
    assert q.sum() == pytest.approx(1)
    assert float(p @ np.arange(4097)) == pytest.approx(mean_n, abs=0.6)
    assert float(q @ np.arange(513)) == pytest.approx(mean_f, abs=0.1)
    for cap in (25000, 60000):
        np.testing.assert_array_equal(law.heights(recipe, cap), law.heights("L", cap))


def test_ordered_comparison_has_a_control_and_an_unseen_size_sample(candidate: Any) -> None:
    controls = candidate.trials()
    assert [(t.recipe, t.seed) for t in controls] == [
        ("L", 36741),
        ("L", 36741),
        ("C", 36741),
        ("D", 36741),
        ("C", 36742),
        ("D", 36742),
    ]
    assert all(t.calibrated and not t.assigned and t.count == 10000 for t in controls)
    strata = import_module("graph_supply.strata")
    for t in controls:
        groups = t.series()
        slots = [i for g in groups for i in g.slots]
        assert sorted(slots) == list(range(t.count))
        assert Counter(strata.role(i) for i in slots) == strata.quotas(t.count)
        assert max(g.width for g in groups) > 256
        assert max(g.rows for g in groups) > 3000
    gpu = import_module("graph_supply.gpu_budget")
    assert gpu.maximum_usd("candidate") < 2


def test_a_refused_memory_probe_does_not_raise_or_replace_a_table(
    candidate: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    records: list[dict[str, Any]] = []

    def reject(job: Any) -> Any:
        return None, dict(address=job.address, status="refused", reason="target_copy")

    monkeypatch.setattr(candidate.plan, "produce", reject)
    candidate.measure_pair(None, records.append)
    assert [r["section"] for r in records] == ["proposal", "proposal", "paired-checkpoint"]
    assert records[2]["status"] == "refused"
    assert [r["address"] for r in records[:2]] == [1010116515, 1000100005]
    assert [r["reason"] for r in records[:2]] == ["target_copy"] * 2
    with pytest.raises(RuntimeError, match="target_copy"):
        candidate.a100.prepare(
            candidate.plan.Job(2, "typed", 2, 4096, 1000000002), None, records.append
        )


def test_aggregate_sums_flash_calls_without_counting_warmup(candidate: Any) -> None:
    report = import_module("graph_supply_audit.regional")
    traces: list[dict[str, Any]] = [
        dict(case=k, calls=n, shape=dims, times_s=[0.001] * 12)
        for k, (n, dims) in candidate.regional.calls(4096, 512).items()
    ]
    rows = report.timings(traces)
    assert sum(r["total_ms"] for r in rows) == pytest.approx(21)
    traces[-1]["times_s"].pop()
    with pytest.raises(ValueError, match="timing"):
        report.timings(traces)


def test_checkpoint_omissions_do_not_inherit_the_resident_pass(candidate: Any) -> None:
    report = import_module("graph_supply_audit.candidate")
    proposals = [
        dict(status="accepted", address=a, rows=4096, width=512) for a in (1010116515, 1000100005)
    ]
    metadata = dict(status="refused", rows=4096, width=512, batch=2)
    with pytest.raises(ValueError, match="refus"):
        report.checkpoint(metadata, proposals)
    proposals[1].update(status="refused", reason="target_copy")
    assert report.checkpoint(metadata, proposals) == [metadata]
    with pytest.raises(ValueError, match="inputs"):
        report.checkpoint(dict(metadata, status="oom", reason="b2"), proposals)
