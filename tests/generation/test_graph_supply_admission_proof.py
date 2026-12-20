"""Lost or contradictory evidence must fail before it can affect a count or price."""

import json
import sys
from importlib import import_module
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import pytest


@pytest.fixture
def audit(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setattr(sys, "path", ["scripts", "scripts/mixture366", *sys.path])
    return import_module("graph_supply_audit.soak")


@pytest.mark.parametrize("group", ["history", "nine-wide"])
def test_scored_proposals_need_the_full_routing_proof_after_admission(
    audit: Any, group: str
) -> None:
    routing = import_module("graph_supply.routing")
    address = next(i for i in range(100) if routing.history_family(i)[0] == "graph-augmented")
    row = dict(group=group, address=address, classes=2, rows=4096, status="accepted")
    score = dict(
        routing_rows=2048,
        routing_engine="sklearn-classifier",
        signal=0.1,
        signal_version=audit.forest.SIGNAL_VERSION,
    )
    audit.check_routing(dict(row, **score))
    audit.check_routing(dict(row, status="refused", reason="128 disjoint graph proposals"))
    for missing in (list(score), *[[k] for k in score]):
        reduced = {k: v for k, v in score.items() if k not in missing}
        for change in ({}, dict(status="refused", raw_status="accepted", reason="screen_simple")):
            with pytest.raises(ValueError, match="routing"):
                audit.check_routing({**row, **reduced, **change})
    for change in (dict(signal=float("nan")), dict(routing_rows=2049), dict(routing_engine="")):
        with pytest.raises(ValueError, match="routing"):
            audit.check_routing({**row, **score, **change})


def test_history_regression_and_non_graph_history_can_be_unscored(audit: Any) -> None:
    routing = import_module("graph_supply.routing")
    for address in range(12):
        row = dict(group="history", address=address, classes=0, rows=1024, status="accepted")
        audit.check_routing(row)
        if routing.history_family(address)[0] != "graph-augmented":
            audit.check_routing(dict(row, classes=3))


@pytest.mark.parametrize(("classes", "kind"), [(2, "simple"), (0, "two_level")])
def test_a_separate_support_refusal_cannot_be_charged_as_an_ordinary_refusal(
    audit: Any, classes: int, kind: str
) -> None:
    check = audit.variable.screen_outcome
    raw = dict(
        quality_version=audit.variable.SCREEN_VERSION,
        classes=classes,
        status="refused",
        raw_status="refused",
        screen="not_scored",
        reason="unpredictable",
    )
    assert check(raw) == "raw"
    changed = dict(
        raw,
        reason="screen_" + kind,
        raw_status="accepted",
        screen=kind,
        oob="accepted",
        shortcut_s=0.01,
        confirmation=bool(classes),
        shuffled=0.25 if classes else None,
    )
    assert check(changed) == kind
    for extra in (
        dict(reason="screen_" + kind),
        dict(shuffled=0.0),
        dict(confirmation=False),
        dict(shortcut_s=0.01),
        dict(reason=8),
    ):
        with pytest.raises(ValueError, match="refusal|selection|screen"):
            check(dict(raw, **extra))
    with pytest.raises(ValueError, match="refusal|selection|screen"):
        check(dict(changed, status="accepted", screen="retained"))


@pytest.mark.parametrize("bad", ["resources", "over", "zero", "prior", "unbalanced"])
def test_failed_gpu_receipts_are_subject_to_the_same_limits(
    audit: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, bad: str
) -> None:
    module = import_module("graph_supply_audit.regional")
    budget = module.gpu_budget
    packet = import_module("graph_supply_audit.receipt")
    cost = budget.maximum_usd("candidate")
    bill: dict[str, Any] = dict(
        phase="candidate",
        resources=json.loads(json.dumps(budget.resources("candidate"))),
        usd=str(cost),
        prior_usd="249",
        gpu_total_usd="5",
        gross_usd="254",
    )
    sample = [
        dict(section="proposal", address=1010116515, status="accepted"),
        dict(section="proposal", address=1010109767, status="refused", reason="target_copy"),
    ]
    monkeypatch.setattr(packet, "packet", Mock(return_value=({}, sample, bill)))
    bill.update(
        {
            "resources": dict(resources={"cpu": 65}),
            "over": dict(gpu_total_usd="76", gross_usd="325"),
            "zero": dict(gpu_total_usd="0", gross_usd="249"),
            "prior": dict(prior_usd="-1", gross_usd="4"),
            "unbalanced": dict(gpu_total_usd="4"),
        }[bad]
    )
    with pytest.raises(ValueError, match="budget|allocation"):
        module.rejected_pair(tmp_path, tmp_path)
    assert not list(tmp_path.iterdir())


def test_rejected_proposals_still_obey_the_support_cap(audit: Any) -> None:
    row = dict(
        group="nine-wide",
        status="refused",
        rows=60000,
        classes=0,
        routing_rows=2048,
        routing_engine="dense",
        signal_version=audit.forest.SIGNAL_VERSION,
    )
    with pytest.raises(ValueError, match="fit"):
        audit.check_routing(dict(row, fit_rows=60000, signal=0.1))
    audit.check_routing(dict(row, fit_rows=4096, signal=0.1))


@pytest.mark.parametrize("reason", ["routing error arithmetic overflow", "nonfinite routing score"])
def test_failed_routing_preserves_its_evidence(audit: Any, reason: str) -> None:
    row = dict(group="nine-wide", status="refused", rows=60000, classes=0, reason=reason)
    for partial in (row, dict(row, cutoff=0.1)):
        with pytest.raises(ValueError, match="routing"):
            audit.check_routing(partial)
    audit.check_routing(
        dict(
            row,
            cutoff=0.1,
            routing_rows=2048,
            routing_engine="dense",
            signal_version=audit.forest.SIGNAL_VERSION,
        )
    )
