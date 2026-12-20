"""Counterfactual quality selection must preserve demand and every failed attempt."""

import sys
from importlib import import_module
from typing import Any

import pytest


@pytest.fixture
def study(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setattr(
        sys,
        "path",
        ["scripts", "scripts/mixture366", "docs/verification/issue367/tabicl", *sys.path],
    )
    return import_module("graph_supply_audit.replacements")


def flagged(study: Any) -> dict[str, Any]:
    slot = next(i for i in range(10000) if study.strata.role(i) == ("typed", 2, "rare"))
    arm = "supplement" if study.observation.template(slot) else "fresh"
    return dict(
        slot=slot,
        arm=arm,
        classes=2,
        balance="rare",
        width=63,
        rows=512,
        address=99,
        fresh=dict(simple=True, confirmed=False, two_level=False),
    )


def test_diagnostic_proposals_are_disjoint_from_the_entire_campaign(study: Any) -> None:
    excluded = study.campaign.start(50_000_000)
    assert excluded <= study.address(0, 0)
    assert study.address(9999, study.variable.LIMIT - 1) < 2**32
    assert study.address(0, study.variable.LIMIT - 1) < study.address(1, 0)
    assert len({study.address(i, 0) % 4 for i in range(4)}) == 4
    for args in ((-1, 0), (0, -1), (10000, 0), (0, study.variable.LIMIT)):
        with pytest.raises(ValueError, match="address"):
            study.address(*args)


def test_same_slot_retry_stops_at_the_first_eligible_table(study: Any) -> None:
    row = flagged(study)

    def draw(job: Any, width: int) -> dict[str, Any]:
        assert job.slot == row["slot"]
        assert job.classes == 2
        assert job.group == "typed"
        assert job.balance == job.eligible == "rare"
        assert job.rows == 512
        assert width == 63
        trial = job.address - study.address(job.slot, 0)
        if trial == 0:
            return dict(selection="refused", status="refused", reason="no_signal")
        if trial == 1:
            return dict(selection="simple", status="accepted", mask_group=row["arm"])
        assert trial == 2
        return dict(selection="retained", status="accepted", mask_group=row["arm"])

    for confirmed in (True, False):
        row["fresh"]["confirmed"] = confirmed
        attempts = list(study.redraw(row, draw=draw))
        assert [r["selection"] for r in attempts] == ["refused", "simple", "retained"]
        assert attempts[0]["reason"] == "no_signal"
        assert attempts[-1]["replaces"] == 99
    row["fresh"]["simple"] = False
    assert not list(study.redraw(row, draw=draw))


def test_different_balance_or_source_is_rejected(study: Any) -> None:
    row = flagged(study)
    with pytest.raises(ValueError, match="role"):
        list(study.redraw(dict(row, balance="other")))

    def wrong_arm(job: Any, width: int) -> dict[str, Any]:
        return dict(selection="retained", status="accepted", mask_group="history")

    with pytest.raises(ValueError, match="arm"):
        list(study.redraw(row, draw=wrong_arm))


def test_trial_limit_cannot_trigger_a_fallback(study: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(study.variable, "LIMIT", 2)

    def refused(job: Any, width: int) -> dict[str, Any]:
        return dict(selection="refused", status="refused", reason="no_signal")

    trials = study.redraw(flagged(study), draw=refused)
    assert next(trials)["selection"] == "refused"
    assert next(trials)["selection"] == "refused"
    with pytest.raises(ValueError, match="exhausted"):
        next(trials)


def test_missing_or_doubled_corrections_never_count_as_a_full_cycle(study: Any) -> None:
    row = flagged(study)
    base = dict(slot=row["slot"], classes=2, address=99, fresh=dict(simple=True, two_level=False))
    good = dict(base, slot=100, address=100, fresh=dict(simple=False, two_level=False))
    event = dict(
        slot=row["slot"],
        selection="retained",
        status="accepted",
        signal=dict(simple=False, two_level=False),
        replaces=99,
        address=study.address(row["slot"], 0),
    )
    corrected = list(study.replace([base, good], [event]))
    assert corrected[0]["address"] == event["address"]
    assert corrected[1] == good
    assert base["fresh"]["simple"]
    for trials in ([], [event, event], [dict(event, replaces=17)], [dict(event, address=0)]):
        with pytest.raises(ValueError, match="order|expected replacement"):
            list(study.replace([base, good], trials))
