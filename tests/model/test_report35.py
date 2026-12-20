"""Adversarial fixtures for paired evaluation and budget-aware admission."""

from importlib import import_module
from typing import Any

import numpy as np
import pytest


@pytest.fixture
def rank(architecture35_scripts: None) -> Any:
    return import_module("architecture35.rank")


def test_bootstrap_keeps_seeds_paired_and_tasks_equal_despite_different_counts(rank: Any) -> None:
    tasks = ["binary"] * 29 + ["multiclass"] * 7 + ["regression"] * 12
    baseline = np.array([0.0] * 29 + [0.06] * 7 + [0.0] * 12)
    residual = np.arange(48) / 1000
    values = np.stack((baseline - residual, baseline + residual))
    summary = rank.estimate(tasks, values)
    assert summary["overall"] == pytest.approx(0.02)
    assert summary["ci95"] == pytest.approx([0.02, 0.02])
    assert summary["family_ci"] == pytest.approx([0.02, 0.02])
    assert summary["per_seed"][0] < 0
    assert summary["per_seed"][1] > 0
    with pytest.raises(ValueError, match="paired"):
        rank.estimate(tasks, values[:1])


@pytest.mark.parametrize(
    ("delta", "worst", "peak", "eligible"),
    [
        (0.01, -0.02, 64, True),
        (0.009, -0.02, 64, False),
        (0.03, -0.0201, 60, False),
        (0.03, 0.01, 64.1, False),
        (0.05, 0.01, None, False),
    ],
)
def test_admission_checks_every_condition(
    rank: Any, delta: float, worst: float, peak: float | None, eligible: bool
) -> None:
    outcome = rank.admission(
        dict(overall=delta, by_task=dict(binary=worst, multiclass=delta, regression=delta)), peak
    )
    assert outcome["eligible"] is eligible


def test_a_partial_capacity_matrix_or_fallback_never_clears_the_gate(rank: Any) -> None:
    audit = import_module("architecture35.audit")
    events = [
        dict(
            stage="capacity",
            rows=n,
            features=512,
            classification=task,
            context=3 * n // 4,
            arm=arm,
            training_s=2.0,
            inference_s=0.1,
            peak_gib=3.0,
            inference_peak_gib=4.0,
            forward_flops=audit.compute.forward("small", arm, n, 512, 3 * n // 4, task),
            mfu=audit.compute.rate(
                audit.compute.forward("small", arm, n, 512, 3 * n // 4, task), 2.0
            ),
        )
        for arm in rank.train.ARMS
        for task in (True, False)
        for n in (4096, 10240)
    ]
    assert audit.capacity(events, "small")["induced-icl"] == 4.0
    with pytest.raises(ValueError, match="matrix"):
        audit.capacity(events[:-1], "small")
    with pytest.raises(ValueError, match="matrix"):
        audit.capacity([*events, events[-1]], "small")
    events[-1]["stage"] = "oom"
    assert audit.capacity(events, "small")["induced-icl"] is None
    with pytest.raises(ValueError, match="MFU"):
        audit.capacity([dict(events[0], mfu=0.7), *events[1:]], "small")


@pytest.mark.parametrize("change", ["arm", "seed", "profile", "steps", "step", "fingerprint"])
def test_a_relabelled_result_cannot_qualify_for_selection(rank: Any, change: str) -> None:
    recipe = rank.train.Recipe("axial", 36702, "small", 10000)
    data = dict(recipe=recipe.record(), step=10000, fingerprint="weights")
    rank.check_model(data, recipe, 10000, "weights")
    if change in ("step", "fingerprint"):
        data[change] = 5000 if change == "step" else "other weights"
    else:
        replacement = dict(arm="tabicl", seed=36701, profile="paper", steps=7500)
        data["recipe"][change] = replacement[change]
    with pytest.raises(ValueError, match="checkpoint"):
        rank.check_model(data, recipe, 10000, "weights")


def test_a_gpu_run_cannot_substitute_another_survey_or_use_too_few_updates(rank: Any) -> None:
    audit = import_module("architecture35.audit")
    qualification = dict(profile="small", steps=10000, tree="source", data="pinned")
    formula = rank.train.Recipe("tabicl", 36701, "small", 10000)
    audit.qualify(qualification, formula, "source", "pinned")
    for field in ("profile", "steps", "tree", "data"):
        with pytest.raises(ValueError, match="survey"):
            audit.qualify(dict(qualification, **{field: None}), formula, "source", "pinned")
    with pytest.raises(ValueError, match="survey"):
        audit.qualify(
            dict(qualification, profile="paper", steps=2500),
            rank.train.Recipe("axial", 36701, "paper", 2500),
            "source",
            "pinned",
        )


@pytest.mark.parametrize("classification", [True, False])
def test_mfu_counter_reconciles_every_dispatched_matrix_shape(
    rank: Any,
    monkeypatch: pytest.MonkeyPatch,
    classification: bool,
) -> None:
    import torch
    from torch.nn import functional as ops

    from r0.modules import model

    linear, attention = ops.linear, ops.scaled_dot_product_attention
    observed: list[int] = []

    def multiply(x: torch.Tensor, w: torch.Tensor, b: torch.Tensor | None = None) -> torch.Tensor:
        observed.append(2 * x.numel() * w.size(0))
        return linear(x, w, b)

    def sdpa(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        observed.append(4 * q.numel() * k.size(-2))
        return attention(q, k, v)

    monkeypatch.setattr(ops, "linear", multiply)
    monkeypatch.setattr(ops, "scaled_dot_product_attention", sdpa)
    compute = import_module("architecture35.compute")
    x = torch.randn(1, 21, 257, generator=torch.Generator().manual_seed(7))
    y = (
        torch.arange(16)[None].remainder(3)
        if classification
        else torch.randn(1, 16, generator=torch.Generator().manual_seed(17))
    )
    for arm in rank.train.ARMS:
        config = model.TabICLv2Config(
            "classification" if classification else "regression", "small", v2_layout=True, trunk=arm
        )
        net = model.TabICLv2(config, rng=torch.Generator().manual_seed(11))
        with torch.no_grad():
            observed.clear()
            net.forward_prepared_tables(x, y, schedule=rank.train.schedule(21))
            assert sum(observed) == compute.forward("small", arm, 21, 257, 16, classification)


def test_trace_rebuilds_brier_and_unscaled_rmse_and_excludes_support_rows(rank: Any) -> None:
    curves = import_module("architecture35.diagnostics")
    cls = curves.points(["a", "b"], ["a", "b"], [[0.8, 0.2], [0.9, 0.1]])
    assert cls["squared"] == pytest.approx([0.08, 1.62])
    assert cls["confidence"] == pytest.approx([0.8, 0.9])
    assert cls["hit"].tolist() == [True, False]
    reg = curves.points([2.0, 6.0], [], [3.0, 4.0])
    assert reg["residual"] == pytest.approx([0.5, -1.0])
    assert reg["squared"] == pytest.approx([1.0, 4.0])
    with pytest.raises(ValueError, match="query"):
        curves.points([2.0, 6.0], [], [99.0, 3.0, 4.0])
