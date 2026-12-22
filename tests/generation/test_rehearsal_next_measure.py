"""A measurement is tied to actual scheduled work and the full wall interval."""

import sys
from dataclasses import replace
from importlib import import_module
from typing import Any

import pytest


@pytest.fixture
def measure(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setattr(sys, "path", ["scripts", "scripts/mixture366", *sys.path])
    return import_module("rehearsal.next_run.measure")


def test_count_only_the_matrix_products_really_executed(measure: Any) -> None:
    demand = import_module("graph_supply.demand")
    n, f = 4096, 512
    trial = measure.packing.select(n, f)
    original = trial.options()["schedule"]
    compact = replace(original, compact_queries=True)
    ref = 3 * demand.batch_forward_flops(
        n, f, demand.context_size(n), False, trial.batch, original, profile="medium"
    )
    row = measure.metrics(trial, False, original, 2.0, 68.5)
    assert row["flops"] == ref
    assert row["mfu"] == pytest.approx(ref / 2 / 312e12)
    assert row["fill"]
    assert row["safe"]
    assert row["tables_per_second"] == trial.batch / 2
    alternative = measure.metrics(trial, False, compact, 2.0, 40.2)
    assert alternative["flops"] < ref
    assert not alternative["fill"]
    assert alternative["safe"]
    assert not measure.metrics(trial, True, original, 1, 72.001)["safe"]
    with pytest.raises(ValueError, match="interval"):
        measure.metrics(trial, True, original, 0, 68)


def test_every_boundary_is_timed_with_both_heads_and_no_oom_fallback(measure: Any) -> None:
    cases = list(measure.cases())
    assert len(cases) == len(set(cases))
    for n, f in [(512, 16), (1024, 64), (4096, 256), (4096, 512), (25000, 512), (60000, 512)]:
        assert {(p.rows, p.width, h) for p, h in cases} >= {(n, f, True), (n, f, False)}
    records = [
        dict(**measure.identity(shape, h), status="complete", seconds=1, peak_gib=68)
        for shape, h in cases
    ]
    assert measure.checked(records)
    for bad in (records[1:], records[::-1], [*records, records[0]]):
        with pytest.raises(ValueError, match="incomplete"):
            measure.checked(bad)
    for override in (
        {"status": "oom"},
        {"peak_gib": 72.01},
        {"peak_gib": float("nan")},
        {"seconds": -1},
    ):
        rows = [dict(records[0], **override), *records[1:]]
        with pytest.raises(ValueError, match="unsafe"):
            measure.checked(rows)


def test_timed_sweep_recomputes_rates_and_covers_all_shapes(measure: Any) -> None:
    rows: list[dict[str, Any]] = []
    for shape, head in measure.cases():
        nominal = measure.metrics(shape, head, shape.options()["schedule"], 4, 66)
        rows.append(
            dict(
                **measure.identity(shape, head),
                **nominal,
                section="step",
                status="complete",
                loss=1,
                grad_norm=3,
                peak_gib=66,
            )
        )
    flops = sum(r["flops"] for r in rows)
    compute = len(rows) * 4
    end = dict(
        section="sweep",
        seconds=120,
        model_s=compute,
        flops=flops,
        tables=sum(r["batch"] for r in rows),
        steps=len(rows),
        mfu=flops / 120 / 312e12,
        compute_mfu=flops / compute / 312e12,
    )
    assert measure.checked_timing([*rows, end]) == end
    for records in (
        rows,
        [*rows, end, end],
        [*rows, dict(end, seconds=119)],
        [*rows, dict(end, mfu=0.99)],
        [*rows, dict(end, tables=0)],
        [*rows[1:], end],
        [rows[1], rows[0], *rows[2:], end],
        [dict(rows[0], peak_gib=78), *rows[1:], end],
        [dict(rows[0], grad_norm=float("inf")), *rows[1:], end],
        [dict(rows[0], flops=12), *rows[1:], end],
    ):
        with pytest.raises(ValueError, match="timed|sweep"):
            measure.checked_timing(records)
