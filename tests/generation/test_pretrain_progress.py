"""The counters read on the console must match the eventual trace audit."""

import sys
from importlib import import_module
from types import SimpleNamespace
from typing import Any

import pytest


@pytest.fixture
def logs(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setattr(sys, "path", ["scripts", "scripts/mixture366", *sys.path])
    return import_module("rehearsal.progress")


def sample(gid: int, n: int, loss: float, end: float) -> dict[str, Any]:
    return dict(
        gid=gid,
        count=n,
        classification=gid != 1,
        rows=512,
        width=32,
        loss=loss,
        model_s=1.0,
        input_s=0.125,
        transfer_s=0.125,
        wait_s=0.25,
        finished=end,
        train_s=1.75,
        peak_gib=65.0 + gid,
        reserved_gib=71.0,
        grad_norm=None if gid == 1 else 0.6,
        stepped=gid != 1,
        optimizer_step=gid + 1,
        progress_suffix=f" processed_tables={n}/40000000 optimizer_tables=1",
        progress=dict(step=gid + 1, lr=None if gid == 1 else 0.0003, skill=0.21234, skill_step=0),
    )


def test_trustworthy_running_loss_and_rates(logs: Any) -> None:
    case = SimpleNamespace(stage="B", calibrated=False)
    series = SimpleNamespace(groups=[0, 1, 2], cases=[case], total=8)
    meter = logs.Performance(series, "paper")
    a, b, c = sample(0, 1, 0.2, 102.0), sample(1, 4, 0.45, 104.0), sample(2, 3, 1.0, 106.0)
    first = meter.update(a)
    assert "phase=B" in first
    assert "reg_pinball=na" in first
    assert "step=1" in first
    assert "eta_segment_s=14" in first
    assert meter.update(b) is None
    last = meter.update(c)
    assert last.startswith("stage=performance ")
    assert [s.split(" ")[0] for s in last.splitlines()] == [
        "stage=performance",
        "stage=loss",
        "stage=utilization",
    ]
    assert all("phase=B step=3" in s for s in last.splitlines())
    assert "wait_passed=False" in last
    assert "class_ce=0.80000" in last
    assert "reg_pinball=0.45000" in last
    assert "class_lr=0.0003" in last
    assert "reg_lr=na" in last
    assert "class_grad=0.600" in last
    assert "segment_tables=8/8" in last
    assert "processed_tables=3/40000000" in last
    assert "peak_gib=67.00" in last
    assert "reserved_gib=71.00" in last
    assert "tables_per_second=1.33" in last
    assert "wait_pct=20.00" in last
    assert "queue_pct=10.00" in last
    assert "last_synthetic_skill=0.21234" in last
    assert "skill_step=0" in last
    summary = logs.variable_gpu.summarize([a, b, c], 100.0, profile="paper")
    work = summary["flops"] / logs.demand.PEAK
    assert f"learner_mfu_pct={100 * work / 3.75:.3f}" in last
    assert f"compute_mfu_pct={100 * work / 3:.3f}" in last
    assert f"segment_mfu_pct={100 * summary['mfu']:.3f}" in last


def test_slow_save_cannot_hide_a_learner_wait_failure(logs: Any) -> None:
    runtime = import_module("rehearsal.runtime")
    series = SimpleNamespace(groups=[0], cases=[SimpleNamespace(calibrated=False)])
    row = sample(0, 1, 0.2, 102.0)
    row["train_s"] = 10.0
    data = runtime.metrics([row], series, "paper")
    assert data["wait"] == pytest.approx(0.20)
    assert data["wait_fraction"] == pytest.approx(0.20)
    assert data["segment_wait_fraction"] == pytest.approx(0.25 / 10.25)
    assert data["wait_passed"] is False


def test_host_report_does_not_invent_missing_cgroup_numbers(logs: Any) -> None:
    line = logs.host("B", dict(step=7, limit=48 << 30, current=None, peak=16 << 30, pss=4 << 30))
    assert "phase=B" in line
    assert "microbatch=7" in line
    assert "current_gib=na" in line
    assert "peak_gib=16.00" in line
    assert "pss_gib=4.00" in line
    assert "limit_gib=48.00" in line


@pytest.mark.parametrize("alert", ["loss_spike", "gradient_spike", "stall", "timer"])
def test_periodic_and_immediate_alerts(logs: Any, alert: str) -> None:
    case = SimpleNamespace(stage="C", calibrated=False)
    series = SimpleNamespace(groups=[0, 1, 2], cases=[case], total=4)
    meter = logs.Performance(series, "paper")
    meter.update(sample(0, 1, 0.75, 12))
    row = sample(1, 1, 0.6, 28 if alert == "timer" else 14)
    if alert == "stall":
        row.update(input_s=1.1, wait_s=1.225)
    elif alert != "timer":
        row[alert] = True
    line = meter.update(row)
    assert line is not None
    if alert != "timer":
        assert "alert=" + alert in line


def test_synthetic_check_by_task_and_maximum_context(logs: Any) -> None:
    result = dict(
        scores=dict(binary=0.3, multiclass=0.4, regression=0.2),
        seconds=1.75,
        alerts=["binary"],
        buckets=[dict(rows=1024, count=250, skill=0.25), dict(rows=60000, count=6, skill=0.125)],
    )
    line = logs.validation("C", 1000, result, baseline=0.35)
    assert "stage=validation source=synthetic phase=C step=1000" in line
    assert "tables=256" in line
    assert "skill=0.30000" in line
    assert "delta=-0.05000" in line
    assert "binary_skill=0.30000" in line
    assert "multiclass_skill=0.40000" in line
    assert "regression_skill=0.20000" in line
    assert "skill_60k=0.12500" in line
    assert "alert=binary" in line
    assert "seconds=1.75" in line


def test_heartbeat_can_report_before_first_update_and_after_a_durable_commit(
    logs: Any, capsys: pytest.CaptureFixture[str]
) -> None:
    packet = dict(job="pretrain-40-0000", stage="A", cursor=10000, stop_at=900.0)
    beat = logs.Heartbeat(packet, start=10.0)
    first = beat.line(40.0)
    assert "stage=heartbeat phase=A" in first
    assert "committed_cursor=10000" in first
    assert "elapsed_s=30" in first
    assert "remaining_s=860" in first
    beat.committed(50000)
    assert "committed_cursor=50000" in beat.line(45.0)
    with pytest.raises(ValueError, match="cursor"):
        beat.committed(10000)
    with logs.heartbeat(packet) as commit:
        commit(50000)
    assert not capsys.readouterr().out
