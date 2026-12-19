"""Audit historical as well as future raw receipts against the executed tiling."""

import sys
from importlib import import_module

import pytest


@pytest.mark.parametrize(
    ("phase", "rows", "width", "batch"),
    [("contextA", 320, 12, 100), ("long25", 25000, 512, 2), ("long60", 60000, 512, 2)],
)
def test_receipts_charge_length_projections_once_per_invocation(
    monkeypatch: pytest.MonkeyPatch, phase: str, rows: int, width: int, batch: int
) -> None:
    monkeypatch.setattr(sys, "path", ["scripts", "scripts/mixture366", *sys.path])
    gpu = import_module("graph_supply.variable_gpu")
    audit = import_module("graph_supply_audit.variable")
    case = gpu.configuration(phase)
    g = gpu.variable.Group(rows, width, tuple(range(batch)))
    sched = case.schedule(g).balanced().options()["schedule"]
    single = (
        3
        * batch
        * gpu.demand.forward_flops(rows, width, gpu.demand.context_size(rows), True, pooled=True)
    )
    actual = 3 * gpu.demand.batch_forward_flops(
        rows, width, gpu.demand.context_size(rows), True, batch, sched
    )
    assert single != actual
    event = dict(
        gid=0,
        rows=rows,
        width=width,
        count=batch,
        classification=True,
        finished=52.0,
        wait_s=0.1,
        input_s=0.1,
        transfer_s=0.0,
        stepped=True,
        peak_gib=68.0,
    )
    old = gpu.summarize([event], 2.0)
    new = gpu.summarize([event], 2.0, case=case, groups=[g])
    assert old["flops"] == single
    assert new["flops"] == actual
    assert new["mfu"] == pytest.approx(actual / (312e12 * 50))
    for raw, header in ((old, dict[str, str]()), (new, {"counter": gpu.demand.BATCH_COUNTER})):
        result = audit.efficiency(header, raw, single, actual)
        assert result["reported_flops"] == raw["flops"]
        assert result["reported_mfu_pct"] == 100 * raw["mfu"]
        assert result["flops"] == actual
        assert result["mfu_pct"] == 100 * new["mfu"]
    for raw, header in (
        (old, {"counter": gpu.demand.BATCH_COUNTER}),
        (new, dict[str, str]()),
        (new, {"counter": "other"}),
        (dict(new, mfu=0.99), {"counter": gpu.demand.BATCH_COUNTER}),
    ):
        with pytest.raises(ValueError, match="MFU"):
            audit.efficiency(header, raw, single, actual)
