"""Interleaved A100 controls charge only the operations the model uses."""

import sys
from dataclasses import replace
from importlib import import_module
from typing import Any

import pytest


@pytest.fixture
def queries(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setattr(sys, "path", ["scripts", "scripts/mixture366", *sys.path])
    return import_module("graph_supply.queries")


def test_compact_trial_has_two_heads_and_equal_true_shapes(queries: Any) -> None:
    trials = list(queries.cases())
    assert len(trials) == 22
    assert {t.classification for t in trials} == {True, False}
    for i, t in enumerate(trials):
        reference = t.schedule(False)
        measured = t.schedule(True)
        assert reference == replace(measured, compact_queries=False)
        assert reference.bf16_grid
        assert reference.packed
        assert reference.pooled
        assert t.work(False) > t.work(True) > 0
        assert queries.order(i) == tuple(reversed(queries.order(i)))
        assert sum(queries.order(i)) == 2
        n, f, b = t.plan.rows, t.plan.width, t.plan.batch
        if t.first:
            assert n == 4096
            assert (f, b) in ((512, 2), (256, 4))
            assert reference.checkpoint_first
            assert not reference.recompute
        if n > 4096 and f == 512:
            assert reference.recompute
            assert b == 2
    for t, u in zip(trials[::2], trials[1::2], strict=True):
        assert t == replace(u, classification=True)
        assert not u.classification


def test_query_probe_cannot_reserve_training_resources(queries: Any) -> None:
    budget = import_module("graph_supply.gpu_budget")
    plan = budget.resources("queries")
    assert plan["gpu"] == "A100-80GB"
    assert plan["cpu"] == (8, 8)
    assert plan["max_containers"] == 1
    assert plan["retries"] == 0
    assert float(budget.maximum_usd("queries")) < 2


def test_audit_catches_inflated_mfu_and_incomplete_pairs(queries: Any) -> None:
    from collections import defaultdict
    from dataclasses import asdict

    audit = import_module("graph_supply_audit.queries")
    events: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for head in (True, False):
        events["warmup"].append(dict(classification=head, compiled_blocks=2))
        ops = (
            "flash_attention",
            "flash_attention_backward",
            "CompiledFunction",
            "CompiledFunctionBackward",
            "_fused_adamw_",
        )
        events["dispatch"].append(dict(classification=head, records=dict.fromkeys(ops, 1)))
    steps = dict.fromkeys((True, False), 2)
    for i, t in enumerate(queries.cases()):
        head = t.classification
        events["query-case"].append(dict(section="query-case", index=i, **asdict(t)))
        if i == 0:
            events["query-oom"].append(dict(index=i, reason="test capacity"))
            continue
        events["query-pair"].append(
            dict(
                index=i,
                loss_ref=0.2,
                loss_test=0.21,
                relative_predictions=0.01,
                relative_gradients=0.02,
                peak_ref=65,
                peak_test=64,
            )
        )
        for j, compact in enumerate(queries.order(i)):
            steps[head] += 1
            events["query-update"].append(
                dict(
                    index=i,
                    position=j,
                    classification=head,
                    compact=compact,
                    count=t.plan.batch,
                    step=steps[head],
                    flops=t.work(compact),
                    seconds=3.0 if compact else 6.0,
                    loss=0.2,
                    grad_norm=2.0,
                    peak_gib=70.0,
                )
            )
    rows = audit.results(events)
    assert rows[0]["status"] == "OOM"
    assert rows[0]["compact_mfu_pct"] is None
    assert rows[1]["speedup"] == 2
    assert rows[1]["compact_mfu_pct"] < 2 * rows[1]["ref_mfu_pct"]
    last = events["query-update"][-1]
    last["flops"] += 1
    with pytest.raises(ValueError, match="query trial"):
        audit.results(events)
    events["query-update"].pop()
    with pytest.raises(ValueError, match="incomplete"):
        audit.results(events)
