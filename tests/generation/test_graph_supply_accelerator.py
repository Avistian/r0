"""An accelerator verdict needs real steps, clocks, BF16 and physical resources."""

import sys
from importlib import import_module
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import pytest


@pytest.fixture
def audit(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setattr(sys, "path", ["scripts", "scripts/mixture366", *sys.path])
    return import_module("graph_supply_audit.accelerator")


def test_update_audit_rejects_recompute_flops_and_premature_clocks(audit: Any) -> None:
    demand = import_module("graph_supply.demand")
    n = 4096
    f = 3 * demand.forward_flops(n, 512, 3072, True)
    items = [
        dict(count=1, classification=True, step=i, loss=0.33, grad_norm=2.7, seconds=0.625)
        for i in [3, 4]
    ]
    stats = dict(
        tables=2,
        classification=2,
        regression=0,
        seconds=1.28,
        flops=2 * f,
        mfu=2 * f / (312e12 * 1.28),
        tables_per_second=2 / 1.28,
    )
    audit.clock(items, stats, n, first=3)
    for problem in (
        dict(mfu=stats["mfu"] * 1.4),
        dict(flops=f * 4),
        dict(tables=4),
        dict(seconds=0.68),
    ):
        with pytest.raises(ValueError, match="clock"):
            audit.clock(items, stats | problem, n, first=3)
    for corrupt in (dict(grad_norm=float("nan")), dict(step=3), dict(count=2), dict(seconds=2)):
        with pytest.raises(ValueError, match="clock"):
            audit.clock([items[0], items[1] | corrupt], stats, n, first=3)


def test_update_wait_includes_cpu_block_and_all_transfer(audit: Any) -> None:
    rows = [
        dict(finished=12.0, input_s=0.03, transfer_s=0.05, wait_s=0.08, train_s=0.92),
        dict(finished=13.0, input_s=0.02, transfer_s=0.04, wait_s=0.06, train_s=0.94),
    ]
    result = dict(
        seconds=2.0,
        wait_fraction=0.07,
        input_s=0.05,
        transfer_s=0.09,
        wait_s=0.14,
        wait_passed=False,
    )
    audit.verify_wait(11.0, rows, result)
    for corrupt in (
        dict(wait_fraction=0.025),
        dict(wait_passed=True),
        dict(input_s=0.14),
        dict(seconds=1.86),
    ):
        with pytest.raises(ValueError, match="wait"):
            audit.verify_wait(11.0, rows, result | corrupt)
    with pytest.raises(ValueError, match="wait"):
        audit.verify_wait(11.0, [rows[0], rows[1] | dict(transfer_s=0.01)], result)


def test_step_gate_includes_each_live_stage_in_overall_verdict(
    audit: Any, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    gate = import_module("graph_supply_audit.gate")
    phases = ["resident", "stages", "live", "live25", "live60", "gate"]

    def receipt(phase: str) -> Any:
        return dict(phase=phase, wall_s=1300), dict(profile=[dict(name="f", device=[])])

    monkeypatch.setattr(audit, "load", receipt)
    monkeypatch.setattr(audit, "resident", Mock(return_value=[]))
    monkeypatch.setattr(
        audit, "live", Mock(return_value=(dict(head="mixed", wait_passed=True, meets_30=True), {}))
    )
    monkeypatch.setattr(audit.transfer, "followups", Mock(return_value=[]))
    monkeypatch.setattr(audit.report, "_write", Mock())
    stages = [dict(stage=s, wait_pct=1.0, mfu_pct=40.0) for s in "ABC"]
    monkeypatch.setattr(gate, "results", Mock(return_value={"gate-live": stages}))
    for i, (wait, mfu) in enumerate(((5.0, 32.0), (1.0, 29.0), (1.0, 30.0))):
        stages[1].update(wait_pct=wait, mfu_pct=mfu)
        assert audit.build(phases, tmp_path / str(i))
        out = capsys.readouterr().out
        assert f"live input wait below 5% {wait < 5}" in out
        assert f"live MFU at least 30% {mfu >= 30}" in out


def test_regional_uses_fused_adamw_and_shared24_uses_muon(audit: Any) -> None:
    assert audit.gpu_budget.optimizer("regional") == "adamw-fused"
    assert audit.gpu_budget.optimizer("shared24") == "muon-v2-fp32"
    assert audit.gpu_budget.optimizer("gate") == "adamw-fused"
    for phase in audit.gpu_budget.STREAM:
        assert audit.gpu_budget.optimizer(phase) == "adamw-fused"


def test_regional_live_dispatch_never_interprets_a_repeat_as_a_new_law(
    audit: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    from collections import defaultdict

    review = import_module("graph_supply_audit.regional")
    law = import_module("graph_supply_audit.law_sweep")
    candidate = import_module("graph_supply_audit.candidate")
    monkeypatch.setattr(review, "_verify", Mock(return_value=([{}], {}, [{}])))

    def validate(groups: Any, *, blocks: int = 2) -> Any:
        assert blocks == 6
        return ([{}], [dict(phase="regional")], [{}])

    monkeypatch.setattr(law, "results", validate)

    def intervals(case: Any, rows: Any, total: Any) -> Any:
        return rows

    monkeypatch.setattr(law, "intervals", intervals)
    monkeypatch.setattr(candidate, "checkpoint", Mock(return_value=[dict(status="oom")]))
    skip = dict(reason="time")
    events: Any = defaultdict(
        list, {"repeat-skip": [skip], "paired-checkpoint": [dict(status="oom")]}
    )
    assert review.results(events)["regional-skip"] == [skip]
    events["repeat-law"].append(dict(phase="regional"))
    with pytest.raises(ValueError, match="contradictory"):
        review.results(events)
    events["repeat-skip"].clear()
    events["repeat-shape-update"].append(dict(gid=7))
    rows = review.results(events)
    assert rows["regional-repeat"] == [dict(gid=7)]
    assert "regional-skip" not in rows
