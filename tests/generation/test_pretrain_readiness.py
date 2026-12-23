"""A saved checkpoint must clear numerical, input, speed and budget checks before promotion."""

from importlib import import_module
from typing import Any

import pytest


@pytest.fixture
def gates(pretrain_scripts: None) -> Any:
    return import_module("pretrain.readiness")


def measured() -> dict[str, Any]:
    return dict(
        short_wait=0.02,
        hardware=dict(
            wait_fraction=0.021, compute_mfu=0.38, max_allocated_gib=70.0, active_mfu=0.37202
        ),
    )


def panel() -> dict[str, Any]:
    return dict(
        synthetic=[
            dict(scores=dict(binary=0.3, multiclass=0.4, regression=0.31)),
            dict(scores=dict(binary=0.32, multiclass=0.38, regression=0.34)),
        ],
        history=[dict(entry=dict(full_length_relative_loss=0.65))],
        final=dict(result=dict(full_length_relative_loss=0.59)),
    )


def test_confirm_preexisting_frozen_generator_proof(
    gates: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert gates.parity()
    monkeypatch.setattr(gates.graph, "VERSION", "changed")
    assert not gates.parity()


@pytest.mark.parametrize(
    ("field", "bad", "reason"),
    [
        ("wait_fraction", 0.05, "learner_wait"),
        ("short_wait", 0.05, "learner_wait"),
        ("compute_mfu", 0.29, "compute_mfu"),
        ("max_allocated_gib", 72.1, "peak"),
        ("active_mfu", 0.295, "active_mfu"),
    ],
)
def test_require_real_throughput_after_pilot(
    gates: Any, field: str, bad: float, reason: str
) -> None:
    audit = measured()
    (audit if field == "short_wait" else audit["hardware"])[field] = bad
    with pytest.raises(gates.stability.Stop, match=reason):
        gates.require("A", audit, panel(), resume=True, price=25, remaining=100)


def test_same_safeguards_as_transition_and_no_untested_resume(gates: Any) -> None:
    approved = gates.require("C", measured(), panel(), resume=True, price=25, remaining=30)
    assert approved["long_gain"] == pytest.approx(0.06)
    assert approved["baseline"]["classification"] == pytest.approx(0.35)
    prior = panel()
    prior["synthetic"][1]["scores"]["regression"] = 0.28
    with pytest.raises(gates.stability.Stop, match="regression_retention"):
        gates.require("B", measured(), prior, resume=True, price=25, remaining=30)
    prior = panel()
    prior["final"]["result"]["full_length_relative_loss"] = 0.649
    with pytest.raises(gates.stability.Stop, match="long_gain"):
        gates.require("C", measured(), prior, resume=True, price=25, remaining=30)
    with pytest.raises(gates.stability.Stop, match="restart"):
        gates.require("A", measured(), panel(), resume=False, price=25, remaining=30)
    with pytest.raises(gates.stability.Stop, match="budget"):
        gates.require("B", measured(), panel(), resume=True, price=31, remaining=30)


def test_report_counts_applied_tables_and_sources_separately(gates: Any) -> None:
    item = dict(
        stage="A",
        start=0,
        end=10000,
        refusals=18000,
        exact=0,
        counts=dict(fits=7450, equal=650, additional=1900),
    )
    stats = gates.totals(None, item, 10000)
    assert stats == dict(
        tables=10000, graphs=7450, extra_draws=1900, equal=650, refusals=18000, exact=0
    )
    assert gates.totals(stats, dict(item, start=10000, end=20000), 20000)["graphs"] == 14900
    with pytest.raises(ValueError, match="count"):
        gates.totals(stats, item, 30000)


@pytest.mark.parametrize(
    ("field", "bad", "reason"),
    [
        ("wait_fraction", 0.05, "learner_wait"),
        ("short_wait", 0.05, "learner_wait"),
        ("compute_mfu", 0.29, "compute_mfu"),
        ("max_allocated_gib", 72.1, "peak"),
        ("active_mfu", 0.295, "active_mfu"),
    ],
)
def test_last_segment_requires_the_same_measured_performance(
    gates: Any, field: str, bad: float, reason: str
) -> None:
    result = measured()
    assert not gates.performance(result)
    (result if field == "short_wait" else result["hardware"])[field] = bad
    assert reason in gates.performance(result)


def test_no_final_credit_without_all_the_anchors_and_frozen_families(gates: Any) -> None:
    actual = dict(tables=40_000_000, equal=2_366_000, exact=200)
    gates.require_census(actual, 40_000_000)
    for k in actual:
        with pytest.raises(ValueError, match="census"):
            gates.require_census(dict(actual, **{k: actual[k] - 1}), 40_000_000)


def test_final_segment_requires_deferred_review(
    gates: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    flags: list[bool] = []

    def checked(*args: Any, final: bool) -> dict[str, Any]:
        flags.append(final)
        return panel()

    monkeypatch.setattr(gates.deferred, "approved", checked)
    gates.final_review({}, "d" * 64, {}, resume=True)
    assert flags == [True]
    with pytest.raises(gates.stability.Stop, match="restart"):
        gates.final_review({}, "d" * 64, {}, resume=False)


def test_measured_mfu_exception_never_relaxes_other_gates(gates: Any) -> None:
    report = measured()
    report["hardware"].update(compute_mfu=0.081, active_mfu=0.08)
    proof = gates.require(
        "B", report, panel(), resume=True, price=1342, remaining=1498, metered=True
    )
    assert proof["compute_mfu"] == 0.081
    with pytest.raises(gates.stability.Stop, match="budget"):
        gates.require("B", report, panel(), resume=True, price=1501, remaining=1498, metered=True)
    for field, value, reason in (
        ("wait_fraction", 0.05, "learner_wait"),
        ("active_mfu", 0, "active_mfu"),
        ("compute_mfu", 0, "compute_mfu"),
        ("max_allocated_gib", 73, "peak"),
    ):
        case = dict(report, hardware=dict(report["hardware"], **{field: value}))
        with pytest.raises(gates.stability.Stop, match=reason):
            gates.require("A", case, panel(), resume=True, price=230, remaining=800, metered=True)
    report["short_wait"] = 0.051
    with pytest.raises(gates.stability.Stop, match="learner_wait"):
        gates.require("A", report, panel(), resume=True, price=230, remaining=800, metered=True)


def test_quote_prices_measured_work_by_stage_and_keeps_full_reservations(gates: Any) -> None:
    from decimal import Decimal

    quote = import_module("pretrain.metered").quote
    a = dict(stage="A", active_s=100, overhead_s=10, tables=10000, timeout=800)
    future = [dict(a, active_s=1000), dict(a, stage="C")]
    audit: dict[str, Any] = dict(
        stage="A", seconds=420, hardware=dict(tables=10000, model_s=196, wait_s=4)
    )
    price = quote([a, *future], [audit])
    assert price["factor"] == 2
    assert price["budget"] >= Decimal("3.60")
    assert price["seconds"] == 2000 + 10 + 210
    crossing = quote([a, dict(a, stage="B")], [audit])
    assert crossing["basis"] == "prior_stage_qualification"
    assert crossing["factor"] == 2
    assert crossing["seconds"] == 420
    with pytest.raises(ValueError, match="measurement"):
        quote([a, *future], [dict(audit, stage="C")])
    audit["hardware"]["model_s"] = float("nan")
    with pytest.raises(ValueError, match="measurement"):
        quote([a, *future], [audit])
