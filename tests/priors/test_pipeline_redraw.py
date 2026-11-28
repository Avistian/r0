"""Later transforms retain fits and named preferences while drawing new raw weights."""

import copy
import json
from dataclasses import asdict
from typing import Any

import numpy as np
import pytest

from r0.modules import priors as p
from r0.modules.priors.lib.generator_snapshot import snapshot_generator


@pytest.mark.parametrize("mode", ["local", "meta", "global"])
@pytest.mark.parametrize("policy", ["shared", "refresh"])
def test_restored_joint_scope_matches_uninterrupted_next_operation(mode: str, policy: str):
    rng = np.random.default_rng(42)
    context = p.JointSamplingContext(rng, mode=mode, categorical_policy=policy)

    def draw(name: str, scope: p.JointSamplingContext):
        with scope.transaction(name) as op:
            op.numerical("scale", p.NumericalParameter("scale", 0.1, 10, scale="log"))
            op.categorical("family", p.CategoricalParameter("family", ("a", "b", "c")))
            with op.transaction("empty"):
                pass
            op.forced_identity("identity", reason="test-fixed")

    draw("first", context)
    record = context.freeze_registry()
    other_rng = copy.deepcopy(rng)
    before = snapshot_generator(other_rng)
    restored = p.JointSamplingContext.from_registry(record, other_rng)
    assert before == snapshot_generator(other_rng)
    assert restored.freeze_registry() == record
    draw("next", context)
    draw("next", restored)
    assert restored.freeze_registry() == context.freeze_registry()
    assert snapshot_generator(other_rng) == snapshot_generator(rng)
    with pytest.raises(ValueError, match="already completed"):
        draw("first", restored)


def initial(mode: str, family: str = "polynomial"):
    rng = np.random.default_rng(14)
    context = p.JointSamplingContext(rng, mode=mode)
    prior = p.JointPipelinePrior(
        gaussian_noise=True,
        weight_family=family,
        converter=p.JointNumericalConverterPrior(allow_kumaraswamy=False, allow_activation=False),
    )
    plan = p.sample_joint_pipeline(context, "first", width=3, groups=("x",), prior=prior)
    fitted = p.fit_batch_node_pipeline(
        plan,
        context.freeze(),
        np.arange(15, dtype=np.float64).reshape(5, 3),
        identity="first-rows",
        raw_rng=np.random.default_rng(11),
        fit_rng=np.random.default_rng(12),
    )
    return context, rng, prior, plan, fitted


@pytest.mark.parametrize("mode", ["local", "meta", "global"])
@pytest.mark.parametrize("family", ["polynomial", "uniform"])
def test_pipeline_redraw_retains_fit_and_respects_named_scope(mode: str, family: str):
    context, rng, prior, plan, fitted = initial(mode, family)
    result = p.redraw_node_pipeline(
        fitted.pipeline,
        prior,
        context.freeze_registry(),
        operation="second",
        named_rng=rng,
        raw_rng=np.random.default_rng(99),
    )
    assert result.pipeline.stages is fitted.pipeline.stages
    assert result.pipeline.l2 is fitted.pipeline.l2
    assert result.pipeline.converters is fitted.pipeline.converters
    assert result.pipeline.channel_importance != fitted.pipeline.channel_importance
    if family == "uniform":
        expected = np.random.default_rng(99).random(3)
        np.testing.assert_allclose(
            result.pipeline.channel_importance, expected / np.sqrt(np.mean(expected**2))
        )
    if mode == "global":
        assert result.sigma == plan.sigma
        assert result.pipeline.node_importance == plan.importance
    else:
        assert (result.sigma, result.pipeline.node_importance) != (plan.sigma, plan.importance)
    assert result.registry.decisions.numerical.preferences == context.freeze().numerical.preferences
    assert p.pipeline_redraw_from_dict(json.loads(json.dumps(asdict(result)))) == result
    result.validate_replay()
    data = asdict(result)
    data["sigma"] *= 2
    with pytest.raises(ValueError, match="replay"):
        p.pipeline_redraw_from_dict(data)


def test_late_redraw_failure_preserves_named_and_raw_streams(monkeypatch: pytest.MonkeyPatch):
    import r0.modules.priors.lib.pipeline_redraw as module

    context, rng, prior, _, fitted = initial("meta")
    raw = np.random.default_rng(99)
    before = (snapshot_generator(rng), snapshot_generator(raw))
    original = module.function_record_cost

    def fail_late(value: Any, limits: p.CausalLimits):
        if isinstance(value, p.PipelineRedraw):
            raise ValueError("late redraw failure")
        return original(value, limits)

    monkeypatch.setattr(module, "function_record_cost", fail_late)
    with pytest.raises(ValueError, match="late redraw failure"):
        p.redraw_node_pipeline(
            fitted.pipeline,
            prior,
            context.freeze_registry(),
            operation="second",
            named_rng=rng,
            raw_rng=raw,
        )
    assert before == (snapshot_generator(rng), snapshot_generator(raw))
