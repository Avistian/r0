"""Confirm fast warnings against the exact three matched CPU panels for one campaign."""

import sys
from collections.abc import Callable
from copy import deepcopy
from importlib import import_module
from pathlib import Path
from typing import Any

import pytest


@pytest.fixture
def modules(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setattr(
        sys, "path", ["scripts", "scripts/mixture366", str(Path(__file__).parent), *sys.path]
    )
    return (
        import_module("graph_supply.review_rules"),
        import_module("test_graph_validation_gates").review,
    )


def series(modules: Any, values: list[float], stage: str = "A") -> Any:
    rules, review = modules
    history = [
        dict(step=i * 5000, sha256=f"{i:064x}", fast=review(rules, "fast", value))
        for i, value in enumerate([0.3, 0.4, 0.5, 0.6][: len(values)])
    ]
    wide = [
        dict(sha256=r["sha256"], scores=review(rules, stage, v))
        for r, v in zip(history, values, strict=True)
    ]
    return history, {"10000": wide[:3]}


@pytest.mark.parametrize("stage", ["A", "B", "C"])
@pytest.mark.parametrize(
    ("losses", "stop"),
    [
        ([0.5, 0.4, 0.3], False),
        ([0.3, 0.4, 0.4], False),
        ([0.3, 0.4, 0.5], True),
        ([0.4, 0.3, 0.5], False),
    ],
)
def test_warning_confirmation(modules: Any, stage: str, losses: list[float], stop: bool) -> None:
    rules, _ = modules
    history, proof = series(modules, losses, stage)
    assert rules.trajectory(history)["stop"]
    decision = rules.trajectory(history, stage=stage, confirmations=proof)
    assert decision["stop"] is stop
    assert decision["best_step"] == 0
    assert decision["increases"] == 2


def test_wrong_or_missing_full_panel_blocks(modules: Any) -> None:
    rules, _ = modules
    history, proof = series(modules, [0.5, 0.4, 0.3])
    changes: list[Callable[[dict[str, Any]], Any]] = [
        lambda p: p["10000"].pop(),
        lambda p: p["10000"].reverse(),
        lambda p: p.update({"15000": p.pop("10000")}),
        lambda p: p["10000"][1]["scores"].update(datasets=9),
        lambda p: p["10000"][1].update(sha256="9" * 64),
    ]
    for change in changes:
        altered = deepcopy(proof)
        change(altered)
        with pytest.raises(ValueError, match="panel|snapshot"):
            rules.trajectory(history, stage="A", confirmations=altered)
    with pytest.raises(ValueError, match="panel|snapshot"):
        rules.trajectory(history, stage="B", confirmations=proof)
    assert rules.trajectory(history, stage="A", confirmations={})["stop"]


def test_each_new_warning_requires_confirmation(modules: Any) -> None:
    rules, review = modules
    history, proof = series(modules, [0.5, 0.4, 0.5, 0.6])
    assert rules.trajectory(history, stage="A", confirmations=proof)["stop"]
    proof["15000"] = proof["10000"][1:] + [
        dict(sha256=history[-1]["sha256"], scores=review(rules, "A", 0.6))
    ]
    assert rules.trajectory(history, stage="A", confirmations=proof)["stop"]
    proof["15000"][2]["scores"] = review(rules, "A", 0.4)
    assert not rules.trajectory(history, stage="A", confirmations=proof)["stop"]
    proof["15000"][0] = dict(proof["15000"][0], scores=review(rules, "A", 0.3))
    with pytest.raises(ValueError, match="panel|snapshot"):
        rules.trajectory(history, stage="A", confirmations=proof)


def test_confirmed_stop_cannot_be_cleared_later(modules: Any) -> None:
    rules, _ = modules
    history, proof = series(modules, [0.1, 0.2, 0.3, 0.4])
    with pytest.raises(ValueError, match="after a development stop"):
        rules.trajectory(history, stage="A", confirmations=proof)


@pytest.mark.parametrize("stage", ["A", "B", "C"])
def test_scoped_to_two_matching_inventories(modules: Any, stage: str) -> None:
    rules, _ = modules
    inventories = {
        "A": "19c5c8b38996072c38a952cf78cf7d4bf9c93ab94efbd1cd3dc262e252041474",
        "B": "ebf4bf05995dbf79c0af79cb2e1316cfccc6a8256fc6005a5c2f110ada25b848",
        "C": "22d80e4aaed6ff0e5148298d5c3bed794f3ba223ab5c720d2b96837cad3cfdc3",
    }
    plan = dict(
        stage=stage,
        version="pretrain-91-7-2-v1",
        inventory_sha256=inventories[stage],
        allocation=[3729001, 40950000, 3150000, 900000],
    )
    identity = {k: dict(plan=plan.copy()) for k in ("classification", "regression")}
    state = dict(journal=dict(validation=dict(stage=stage)), identity=identity)
    assert rules.can_confirm(state)
    identity["regression"]["plan"]["inventory_sha256"] = "0" * 64
    assert not rules.can_confirm(state)


def test_full_scores_remain_bound_when_snapshots_expire(modules: Any) -> None:
    rules, review = modules
    deferred = import_module("graph_supply.deferred")
    history, proof = series(modules, [0.5, 0.4, 0.3])
    for i in range(3, 6):
        history.append(dict(step=5000 * i, sha256=f"{i:064x}", fast=review(rules, "fast", 0.15)))
    requests = [dict(step=r["step"], sha256=r["sha256"], weights="c" * 64) for r in history]
    marker = dict(stage="A", requests=requests, complete=False, synthetic=[])
    results = [dict(sha256=r["sha256"], scores=r["fast"]) for r in history]
    results.insert(1, proof["10000"][0])
    receipt = dict(status="PARTIAL", results=results, confirmations=proof)
    released = deferred.released(marker, receipt)
    assert set(released) == {r["sha256"] for r in history[:3]}
    for item in proof["10000"]:
        assert released[item["sha256"]]["A"] == rules.digest(item)
    prior = dict(stage="A", approvals={"A": receipt})
    evidence = import_module("pretrain.evidence")
    evidence.review_history(prior, receipt, 25000, complete=False)
    with pytest.raises(ValueError, match="earlier full-panel"):
        evidence.review_history(prior, dict(receipt, confirmations={}), 25000, complete=False)
