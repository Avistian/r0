"""Actual incoming rows, rather than independent substitutes, determine batch fits."""

import json
from dataclasses import asdict, replace
from typing import Any

import numpy as np
import pytest
import torch

from r0.modules import priors as p
from r0.modules.priors.lib.generator_snapshot import GeneratorSnapshot
from r0.modules.priors.lib.joint_pipeline_plans import sample_joint_pipeline
from r0.modules.priors.lib.node_pipeline import PipelineEvaluation


def _plan(*, warp: bool = False) -> tuple[p.JointPipelinePlan, p.JointSamplingRecord]:
    context = p.JointSamplingContext(np.random.default_rng(0), mode="global")
    prior = p.JointPipelinePrior(
        weight_family="uniform",
        l2_normalization=False,
        node_importance=False,
        converter=p.JointNumericalConverterPrior(allow_kumaraswamy=warp, allow_activation=False),
    )
    plan = sample_joint_pipeline(context, "node", width=2, groups=("x",), prior=prior)
    return plan, context.freeze()


@pytest.mark.parametrize("engine", ["PCG64", "Philox", "MT19937"])
@pytest.mark.parametrize("rows", [1, 3])
def test_batch_fit_retains_exact_rows_and_literal_standardization(engine: str, rows: int) -> None:
    plan, decisions = _plan()
    values = np.array([[2.0, 7.0], [4.0, 11.0], [9.0, 13.0]])[:rows]
    untouched = values.copy()
    raw = np.random.Generator(getattr(np.random, engine)(21))
    control = np.random.Generator(getattr(np.random, engine)(21))
    weights = control.random(2)
    factors = weights / np.sqrt(np.mean(weights**2))
    fit = p.fit_batch_node_pipeline(
        plan,
        decisions,
        values,
        identity="actual-batch",
        raw_rng=raw,
        fit_rng=np.random.default_rng(22),
    )
    np.testing.assert_array_equal(fit.calibration.sample, values)
    np.testing.assert_array_equal(values, untouched)
    standard = fit.pipeline.stages[0]
    expected = (values - values.mean(axis=0)) / (values.std(axis=0) + 1e-4)
    np.testing.assert_allclose(standard.apply(torch.tensor(values)).numpy(), expected)
    np.testing.assert_allclose(fit.pipeline.channel_importance, factors)
    evaluation = PipelineEvaluation(fit.pipeline, 0, None)
    state, readout = evaluation.finish(evaluation.before_noise(torch.tensor(values)))
    np.testing.assert_allclose(state.numpy(), expected * factors)
    np.testing.assert_array_equal(state.numpy(), readout.numpy())
    np.testing.assert_array_equal(raw.random(4), control.random(4))
    assert p.batch_pipeline_fit_from_dict(json.loads(json.dumps(asdict(fit)))) == fit
    fit.validate_replay()


def test_changed_batch_changes_fit_not_named_choices() -> None:
    plan, decisions = _plan(warp=True)
    values = np.array([[2.0, 7.0], [4.0, 11.0], [9.0, 13.0]])

    def fit(x: np.ndarray):
        return p.fit_batch_node_pipeline(
            plan,
            decisions,
            x,
            identity="batch",
            raw_rng=np.random.default_rng(1),
            fit_rng=np.random.default_rng(2),
        )

    left, right = fit(values), fit(values + np.array([20.0, -10.0]))
    assert left.plan == right.plan
    assert left.decisions == right.decisions
    assert left.calibration != right.calibration
    assert left.pipeline.stages[0] != right.pipeline.stages[0]
    assert left.final == right.final
    corrupted = asdict(left)
    corrupted["calibration"]["sample"] = tuple(tuple(float(v) for v in row) for row in values + 1)
    with pytest.raises(ValueError, match="replay|digest"):
        p.batch_pipeline_fit_from_dict(corrupted)


def test_batch_admission_and_late_failure_preserve_both_streams(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    plan, decisions = _plan()
    raw, fit = np.random.default_rng(1), np.random.default_rng(2)
    before = json.dumps([raw.bit_generator.state, fit.bit_generator.state])
    values = np.array([[2.0, 7.0], [4.0, 11.0]])
    with pytest.raises(ValueError, match="budget|limit"):
        p.fit_batch_node_pipeline(
            plan,
            decisions,
            values,
            identity="batch",
            raw_rng=raw,
            fit_rng=fit,
            limits=replace(p.CausalLimits(), parameters=10),
        )
    assert json.dumps([raw.bit_generator.state, fit.bit_generator.state]) == before
    from r0.modules.priors.lib import joint_pipeline_realization as implementation

    def fail(*args: object, **kwargs: object):
        raise ValueError("late standardization failure")

    monkeypatch.setattr(implementation, "calibrate_standardization", fail)
    with pytest.raises(ValueError, match="late standardization"):
        p.fit_batch_node_pipeline(
            plan, decisions, values, identity="batch", raw_rng=raw, fit_rng=fit
        )
    assert json.dumps([raw.bit_generator.state, fit.bit_generator.state]) == before


def test_batch_replay_rejects_geometry_before_rng_restore(monkeypatch: pytest.MonkeyPatch) -> None:
    plan, decisions = _plan()
    receipt = p.fit_batch_node_pipeline(
        plan,
        decisions,
        np.ones((2, 2)),
        identity="batch",
        raw_rng=np.random.default_rng(1),
        fit_rng=np.random.default_rng(2),
    )
    data = asdict(receipt)
    data["calibration"]["sample"] = ((1.0,), (2.0,))

    def forbidden(*args: object, **kwargs: object):
        raise AssertionError("must admit before restoring streams")

    monkeypatch.setattr(GeneratorSnapshot, "restore", forbidden)
    with pytest.raises(ValueError, match="width"):
        p.batch_pipeline_fit_from_dict(data)


@pytest.mark.parametrize("field", ["weights", "pipeline", "raw", "final"])
def test_batch_replay_binds_derived_values_and_final_streams(field: str) -> None:
    plan, decisions = _plan()
    fit = p.fit_batch_node_pipeline(
        plan,
        decisions,
        np.array([[2.0, 7.0], [4.0, 11.0], [9.0, 13.0]]),
        identity="batch",
        raw_rng=np.random.default_rng(1),
        fit_rng=np.random.default_rng(2),
    )
    data = json.loads(json.dumps(asdict(fit)))
    if field == "weights":
        data[field] = None
    elif field == "pipeline":
        data[field]["node_importance"] = 2.0
    elif field == "raw":
        data[field][0]["role"] = "tampered"
    else:
        data[field][0]["digest"] = "0" * 64
    with pytest.raises(ValueError, match="replay"):
        p.batch_pipeline_fit_from_dict(data)


def test_batch_activation_fit_late_failure_restores_fit_and_raw_streams(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    context = p.JointSamplingContext(np.random.default_rng(0), mode="global")
    plan = sample_joint_pipeline(
        context,
        "node",
        width=2,
        groups=("x", "x"),
        prior=p.JointPipelinePrior(
            weight_family="uniform",
            l2_normalization=False,
            converter=p.JointNumericalConverterPrior(allow_kumaraswamy=False),
        ),
    )
    assert all(c.mode == "act" for c in plan.converters)
    values = np.array([[2.0, 7.0], [4.0, 11.0], [9.0, 13.0]])
    raw, fit = np.random.default_rng(1), np.random.default_rng(2)
    receipt = p.fit_batch_node_pipeline(
        plan,
        context.freeze(),
        values,
        identity="batch",
        raw_rng=raw,
        fit_rng=fit,
    )
    assert p.batch_pipeline_fit_from_dict(asdict(receipt)) == receipt
    assert sum(draw.role == "activation-shift-rows" for draw in receipt.raw) == 2
    from r0.modules.priors.lib import joint_pipeline_realization as implementation

    original = implementation.reconstruct_source_activation
    calls = 0

    def fail_second(*args: Any, **kwargs: Any):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise ValueError("second activation failure")
        return original(*args, **kwargs)

    monkeypatch.setattr(implementation, "reconstruct_source_activation", fail_second)
    before = json.dumps([raw.bit_generator.state, fit.bit_generator.state])
    with pytest.raises(ValueError, match="second activation"):
        p.fit_batch_node_pipeline(
            plan,
            context.freeze(),
            values,
            identity="batch",
            raw_rng=raw,
            fit_rng=fit,
        )
    assert calls == 2
    assert json.dumps([raw.bit_generator.state, fit.bit_generator.state]) == before
