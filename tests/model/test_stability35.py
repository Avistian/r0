"""Prevent comparing models which can fit a marginal without using the support labels."""

from importlib import import_module
from typing import Any

import pytest


@pytest.fixture
def stability(architecture35_scripts: None) -> Any:
    return import_module("architecture35.stability")


def control() -> dict[str, dict[str, float]]:
    return {
        "binary": dict(error=0.16, shuffled=0.18, spread=0.04, baseline=0.22, count=12),
        "multiclass": dict(error=0.43, shuffled=0.46, spread=0.2, baseline=0.6, count=12),
        "regression": dict(error=0.67, shuffled=0.95, spread=0.51, baseline=0.94, count=24),
    }


@pytest.mark.parametrize("task", ["binary", "multiclass", "regression"])
@pytest.mark.parametrize("defect", ["spread", "response", "error", "size", "nonfinite"])
def test_skill_without_label_dependence_fails(stability: Any, task: str, defect: str) -> None:
    scores = control()
    assert stability.passes(scores)
    row = scores[task]
    if defect == "spread":
        row["spread"] = 1e-5
    elif defect == "response":
        row["shuffled"] = row["error"] + 1e-6
    elif defect == "error":
        row.update(error=row["baseline"] + 0.1, shuffled=1.5)
    elif defect == "size":
        row["count"] -= 1
    else:
        row["error"] = float("nan")
    assert not stability.passes(scores)


def test_confirming_tables_disjoint_from_development_probe(stability: Any) -> None:
    entries = [(i, 5, k) for i in range(96) for k in (0, 0, 2, 4)]
    meta = dict(entries=entries, orders={str(s): list(range(len(entries))) for s in (36701, 36702)})
    pilot = stability.sample(meta, 72)
    confirmation = stability.sample(meta, 72, confirm=True)
    assert len(set(pilot)) == len(set(confirmation)) == 48
    assert set(pilot).isdisjoint(confirmation)


def test_optimizer_proof_cannot_be_substituted_for_another(stability: Any) -> None:
    screen = import_module("architecture35.screen")
    base = [
        "flash_attention_forward",
        "flash_attention_backward",
        "CompiledFunction",
        "CompiledFunctionBackward",
    ]
    adamw = [*base, "aten::_fused_adamw_"]
    muon = [*base, "r0::muon-v2-fp32", "aten::bmm"]
    screen.verify_operators("scaled", adamw)
    screen.verify_operators("muon", muon)
    for method, keys in (
        ("muon", adamw),
        ("muon", muon[:-1]),
        ("scaled", muon),
        ("muon", [*muon, "aten::attention_math"]),
    ):
        with pytest.raises(ValueError, match="proof|backend"):
            screen.verify_operators(method, keys)


def test_one_failed_replication_vetoes_selection(stability: Any) -> None:
    rank = import_module("architecture35.rank")
    checks = [
        dict(seed=s, arm=a, method="muon", step=5000, metrics=control(), passed=True)
        for a in rank.train.ARMS
        for s in rank.frozen.SCHEDULES
    ]
    assert rank.ready(checks, "muon")
    assert not rank.ready(checks[:-1], "muon")
    assert not rank.ready(checks, "scaled")
    assert not rank.ready([], "original")
    checks[-1]["metrics"]["regression"]["spread"] = 0.0001
    assert not rank.ready(checks, "muon")


def test_repaired_checkpoint_requires_the_same_protocol(stability: Any) -> None:
    evaluate = import_module("architecture35.evaluate")
    recipe = stability.train.Recipe("tabicl", 36701, "small", 5000, "muon")
    with pytest.raises(ValueError, match="starting"):
        evaluate.load(recipe, None, 0)
    audit = import_module("architecture35.audit")
    q = dict(profile="small", steps=5000, method="scaled", tree="x", data="y")
    with pytest.raises(ValueError, match="survey"):
        audit.qualify(q, recipe, "x", "y")


def test_qualification_requires_all_planned_calls_and_one_spare(stability: Any) -> None:
    audit = import_module("architecture35.audit")
    times = dict.fromkeys(stability.train.ARMS, 0.2)
    maximum = audit.budget.maximum("train")
    assert audit.repair_horizon(times, 8 * maximum) == 0
    assert audit.repair_horizon(times, 9 * maximum) == 5000
    times["axial"] = 0.3
    assert audit.repair_horizon(times, 10 * maximum) == 0
    assert audit.repair_horizon(times, 11 * maximum) == 5000


def test_committed_repair_must_follow_pilot_priority_and_budget(stability: Any) -> None:
    evidence = import_module("architecture35.evidence")
    q = dict(
        profile="small",
        tree="trained",
        data="pinned",
        pilot="only",
        method="muon",
        steps=5000,
        seconds=dict.fromkeys(stability.train.ARMS, 0.2),
        remaining_usd="22",
    )
    results = [dict(method=m, step=1500, metrics=control(), passed=True) for m in stability.METHODS]
    pilot = dict(
        profile="small",
        tree="trained",
        data="pinned",
        app="only",
        selected="muon",
        outcomes=results,
    )
    evidence.verify_method(q, pilot)
    for key, value in (
        ("steps", 2500),
        ("tree", "other"),
        ("pilot", "wrong"),
        ("method", "scaled"),
        ("remaining_usd", "2"),
    ):
        with pytest.raises(ValueError, match="qualification"):
            evidence.verify_method(dict(q, **{key: value}), pilot)
    results[0]["metrics"]["regression"]["spread"] = 0.0001
    with pytest.raises(ValueError, match="stability"):
        evidence.verify_method(q, pilot)
    results[0]["passed"] = False
    assert stability.select(results) == "scaled"
    results[1]["metrics"]["regression"]["spread"] = 0.00005
    results[1]["passed"] = False
    assert stability.select(results) is None


def test_consistent_confirmation_uses_the_same_checkpoint_and_data(stability: Any) -> None:
    audit = import_module("architecture35.confirm")
    gpu = dict(
        seed=36701, arm="latent-row", method="scaled", step=5000, metrics=control(), passed=True
    )
    cpu = dict(gpu, fingerprint="exact", data="source")
    audit.check(gpu, cpu, "exact", "source")
    for field in ("arm", "seed", "step", "method", "fingerprint", "data", "passed"):
        with pytest.raises(ValueError, match="confirmation"):
            audit.check(gpu, dict(cpu, **{field: None}), "exact", "source")
    cpu["metrics"] = control()
    cpu["metrics"]["regression"]["spread"] = 0.00001
    with pytest.raises(ValueError, match="confirmation"):
        audit.check(gpu, cpu, "exact", "source")


def test_paired_arms_must_share_all_control_tensors(stability: Any) -> None:
    import torch

    confirm = import_module("architecture35.confirm")
    weights = {"row": torch.ones(3, 5), "norm": torch.zeros(3)}
    extra = dict(weights, receivers=torch.rand(8))
    confirm.match_start(weights, extra)
    for mutated in (
        {"row": weights["row"]},
        dict(extra, norm=weights["norm"] + 1e-6),
        dict(extra, row=weights["row"].half()),
    ):
        with pytest.raises(ValueError, match="shared"):
            confirm.match_start(weights, mutated)


def test_diagnostic_reuses_fourth_window_after_only_matched_horizons(stability: Any) -> None:
    probe = import_module("architecture35.probe")
    build = stability.train.Recipe
    for steps, method in ((7500, "original"), (5000, "muon"), (5000, "scaled")):
        probe.check_recipe(build("tabicl", 36701, "small", steps, method))
    for profile, steps in (("paper", 7500), ("small", 10000), ("small", 5000)):
        with pytest.raises(ValueError, match="small"):
            probe.check_recipe(build("tabicl", 36701, profile, steps))
