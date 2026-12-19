"""An accelerated consumption clock measures real input transfer, never optimizer speed."""

import sys
from importlib import import_module
from typing import Any

import pytest


@pytest.fixture
def live(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setattr(sys, "path", ["scripts", "scripts/mixture366", *sys.path])
    return import_module("graph_supply.live_training")


@pytest.mark.parametrize(
    ("phase", "rows"), [("mixed4", 4096), ("mixed25", 25000), ("mixed60", 60000), ("flex4", 4096)]
)
def test_demand_charges_every_transfer_and_uses_the_faster_pooled_model(
    live: Any, phase: str, rows: int
) -> None:
    pace = import_module("graph_supply.transfer")
    demand = import_module("graph_supply.demand")
    name = pace.FOLLOW[phase]
    case = live.configuration(name)
    assert case.rows == rows
    assert case.count >= 2 * case.workers
    assert case.workers + 2 <= 64
    assert case.stratified == (rows == 4096)
    assert case.target == 0.5
    assert case.rate > demand.tables_per_second(rows, 512, 0.5)
    previous = 10.0
    receipts: list[dict[str, Any]] = []
    for i in range(case.count):
        delay = 0.01 / case.rate
        total = 2 * delay + 1 / case.rate
        t = previous + total
        receipts.append(
            dict(
                step=i + 1,
                address=i,
                slot=i,
                count=1,
                classification=True,
                input_s=delay,
                transfer_s=delay,
                wait_s=2 * delay,
                train_s=1 / case.rate,
                finished=t,
            )
        )
        previous = t
    result = live.summarize(case, receipts, 10.0)
    assert result["wait_fraction"] == pytest.approx(0.02 / 1.02)
    assert result["overrun_fraction"] == pytest.approx(0.02 / 1.02)
    assert result["passed"]
    assert not {"mfu", "tflops", "loss", "meets_30", "flops"} & result.keys()
    receipts[-1]["train_s"] += case.count / case.rate
    receipts[-1]["finished"] += case.count / case.rate
    assert not live.summarize(case, receipts, 10.0)["passed"]
    receipts[-1]["wait_s"] = 0
    with pytest.raises(ValueError, match="timing"):
        live.summarize(case, receipts, 10.0)


def test_paced_copy_uses_real_input_and_cannot_pass_as_a_training_update(
    live: Any,
) -> None:
    pace = import_module("graph_supply.transfer")
    captured: list[dict[str, Any]] = []
    pace.record(captured.append, "transfer4", dict(section="update", train_s=0.10, transfer_s=0.03))
    assert captured == [
        dict(section="transfer4", event=dict(section="copy", paced_s=0.10, transfer_s=0.03))
    ]
    case = live.configuration("transfer4")
    with pytest.raises(ValueError, match="GPU"):
        pace.advance(case, None, 1)


def test_audit_refuses_substituted_sources_forged_speed_and_disappearing_input_wait(
    live: Any,
) -> None:
    from dataclasses import asdict

    audit = import_module("graph_supply_audit.accelerator")
    pace = import_module("graph_supply.transfer")
    case = live.configuration("transfer4")
    plan = import_module("graph_supply.plan").Plan(case.rows, offset=case.offset, stratified=True)
    records: list[dict[str, Any]] = []

    def record(**event: Any) -> None:
        pace.record(records.append, "transfer4", event)

    record(section="device", gpu="test")
    record(section="case", **asdict(case))
    record(section="cold", seconds=3.0, start=100.0)
    steps: list[dict[str, Any]] = []
    now = 100.0
    for i in range(case.count):
        job = plan.issue(i)
        record(
            section="attempt",
            status="accepted",
            active=503,
            fit_rows=3072,
            min_class=200 if getattr(job, "balance", None) == "rare" else 795,
            **vars(job),
        )
        delay = 0.01 / case.rate
        now += delay + 1 / case.rate
        step: dict[str, Any] = dict(
            step=i + 1,
            address=job.address,
            slot=i,
            count=1,
            classification=bool(job.classes),
            group=job.group,
            input_s=0.0,
            transfer_s=delay,
            wait_s=delay,
            train_s=1 / case.rate,
            finished=now,
        )
        record(section="update", **step)
        steps.append(step)
    record(
        section="live",
        status="complete",
        cold_s=3.0,
        outcomes={"accepted": case.count},
        **live.summarize(case, steps, 100.0),
    )
    result = audit.transfers("transfer4", records, "test")
    assert result["count"] == case.count
    assert result["passed"]
    assert result["equal"] * 200 == case.count * 13
    records[-1]["event"]["target_per_second"] *= 2
    with pytest.raises(ValueError, match="clock"):
        audit.transfers("transfer4", records, "test")
    records[-2]["event"]["transfer_s"] = 0
    with pytest.raises(ValueError, match="wait handoff"):
        audit.transfers("transfer4", records, "test")
    records[-1]["event"]["target_per_second"] /= 2
    records[-2]["event"]["transfer_s"] = steps[-1]["transfer_s"]
    records[-3]["event"]["group"] = "other"
    with pytest.raises(ValueError, match="role"):
        audit.transfers("transfer4", records, "test")


def test_ramp_times_both_faster_rates_and_competes_for_exact_cells(
    live: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    transfers = import_module("graph_supply.transfer")
    budget = import_module("graph_supply.gpu_budget")
    c = live.configuration("ramp4")
    assert c.matching
    assert c.diagnostics
    assert c.count == 200
    assert c.workers + 2 == 64
    assert budget.resources("ramp4")["timeout"] == 640
    assert float(budget.maximum_usd("ramp4")) < 2
    phases: list[str] = []
    events: list[dict[str, Any]] = []

    def simulated(phase: str, emit: Any, deadline: float) -> None:
        phases.append(phase)
        emit({"section": "live", "phase": phase})

    monkeypatch.setattr(live, "_run", simulated)
    live.run("ramp4", events.append)
    assert phases == ["ramp4", "ramp30", "ramp40"]
    assert [r["section"] for r in events] == ["live", "ramp30", "ramp40"]
    assert phases[1:] == list(transfers.followups("ramp4"))
    assert not transfers.followups("live")
    assert transfers.followups("mixed4") == ("transfer4",)
    offsets = {c.offset}
    for phase, target in zip(phases[1:], (0.3, 0.4), strict=True):
        check = live.configuration(phase)
        assert check.stratified
        assert check.matching
        assert check.target == target
        assert check.rows == 4096
        assert check.count >= 800
        assert check.count % 200 == 0
        assert check.offset not in offsets
        offsets.add(check.offset)


def test_sampling_costs_does_not_change_the_draw_or_drop_a_refusal(live: Any) -> None:
    profile = import_module("graph_supply.proposal_profile")
    plan = import_module("graph_supply.plan")

    def draw(job: Any) -> tuple[None, dict[str, Any]]:
        return None, dict(status="refused", reason="deliberate", address=job.address)

    n = 0
    for i in range(120):
        job = plan.Job(i, "typed", 2, 4096, 1_000_000_000 + i)
        assert not profile.selected(plan.Job(i, "history", 2, 4096, job.address))
        if not profile.selected(job):
            continue
        n += 1
        table, record = profile.run(draw, job)
        assert table is None
        measured = record.pop("profile")
        assert measured["seconds"] > 0
        assert measured["seconds"] >= sum(row[2] for row in measured["hot"])
        assert all("/" not in row[0] for row in measured["hot"])
        assert record == draw(job)[1]
    assert n == 40
