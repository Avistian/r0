"""Actual-row category fits preserve center membership, decisions and RNG custody."""

import json
from dataclasses import asdict, replace
from typing import Any, cast

import numpy as np
import pytest

from r0.modules import priors as p
from r0.modules.priors.lib.categorical_converter import CONVERTER_MODES
from r0.modules.priors.lib.categorical_converter_plans import sample_categorical_converter
from r0.modules.priors.lib.generator_snapshot import GeneratorSnapshot


def setup(mode: str):
    context = p.JointSamplingContext(np.random.default_rng(2))
    functions = p.JointFunctionPrior(
        functions="lin", matrix=p.JointMatrixPrior(families=("gaussian",))
    )
    prior = p.CategoricalConverterPrior(
        modes=(mode,),
        function=functions,
        embeddings=p.JointRootPrior(families=("gaussian",), function=functions),
        version="independent-category-converter-source-logits-prior-v1",
    )
    plan = sample_categorical_converter(
        context, "category", vocabulary=("a", "b", "c"), calibration_rows=5, prior=prior
    )
    values = np.arange(5 * plan.width, dtype=np.float64).reshape(5, plan.width)
    return plan, context.freeze(), values


def fit(mode: str):
    plan, decisions, values = setup(mode)
    return p.fit_batch_categorical_converter(
        plan,
        decisions,
        values,
        name="cat",
        identity="actual-rows",
        raw_rng=np.random.default_rng(31),
        calibration_rng=np.random.default_rng(32),
        fit_rng=np.random.default_rng(33),
    )


@pytest.mark.parametrize("mode", CONVERTER_MODES)
def test_all_batch_category_modes_exact_rows_and_replay(mode: str) -> None:
    result = fit(mode)
    realization = result.realization
    assert realization.version == "actual-batch-category-converter-realization-v1"
    np.testing.assert_array_equal(realization.calibration.sample, setup(mode)[2])
    if mode.startswith("neighbor_"):
        expected = np.random.default_rng(33).permutation(5)
        assert realization.permutation == tuple(expected)
        np.testing.assert_array_equal(
            realization.converter.representatives,
            np.asarray(realization.calibration.sample)[expected[:3]],
        )
    decoded = p.batch_categorical_fit_from_dict(json.loads(json.dumps(asdict(result))))
    assert decoded == result
    result.validate_replay()


def test_batch_category_geometry_admitted_before_rng_restore(monkeypatch: pytest.MonkeyPatch):
    data = asdict(fit("neighbor_disc"))
    data["realization"]["calibration"]["sample"] = ((1.0,),)

    def forbidden(*args: object, **kwargs: object):
        raise AssertionError("geometry must reject before restore")

    monkeypatch.setattr(GeneratorSnapshot, "restore", forbidden)
    with pytest.raises(ValueError, match="geometry"):
        p.batch_categorical_fit_from_dict(data)


@pytest.mark.parametrize("field", ["permutation", "version", "raw_stop"])
def test_batch_category_rejects_changed_fit_receipt(field: str):
    data = asdict(fit("neighbor_disc"))
    data["realization"][field] = {
        "permutation": (),
        "version": "independent-category-converter-realization-v1",
        "raw_stop": -1,
    }[field]
    with pytest.raises(ValueError, match="replay"):
        p.batch_categorical_fit_from_dict(data)


def test_batch_category_failure_rolls_back_all_streams(monkeypatch: pytest.MonkeyPatch):
    import r0.modules.priors.lib.batch_categorical_fit as module

    plan, decisions, values = setup("softmax_disc")
    streams = [np.random.default_rng(i) for i in range(3)]
    before = [json.dumps(s.bit_generator.state, sort_keys=True) for s in streams]
    original = module.function_record_cost

    def fail_late(value: Any, limits: p.CausalLimits):
        if isinstance(value, p.BatchCategoricalFit):
            raise ValueError("late receipt failure")
        return original(value, limits)

    monkeypatch.setattr(module, "function_record_cost", fail_late)
    with pytest.raises(ValueError, match="late receipt failure"):
        p.fit_batch_categorical_converter(
            plan,
            decisions,
            values,
            name="cat",
            identity="rows",
            raw_rng=streams[0],
            calibration_rng=streams[1],
            fit_rng=streams[2],
        )
    assert before == [json.dumps(s.bit_generator.state, sort_keys=True) for s in streams]
    with pytest.raises(ValueError, match="budget|limit"):
        p.fit_batch_categorical_converter(
            plan,
            decisions,
            values,
            name="cat",
            identity="rows",
            raw_rng=streams[0],
            calibration_rng=streams[1],
            fit_rng=streams[2],
            limits=replace(p.CausalLimits(), parameters=10),
        )
    assert before == [json.dumps(s.bit_generator.state, sort_keys=True) for s in streams]


@pytest.mark.parametrize("bad", ["nan", "float32", "rows", "offset"])
def test_batch_category_invalid_input_leaves_streams_unchanged(bad: str):
    plan, decisions, values = setup("neighbor_disc")
    streams = [np.random.default_rng(i) for i in range(3)]
    before = [json.dumps(s.bit_generator.state, sort_keys=True) for s in streams]
    if bad == "nan":
        values[0, 0] = np.nan
    if bad == "float32":
        values = values.astype(np.float32)
    if bad == "rows":
        values = values[:-1]
    with pytest.raises(ValueError, match="input|offset"):
        p.fit_batch_categorical_converter(
            plan,
            decisions,
            cast(Any, values),
            name="cat",
            identity="rows",
            start=-1 if bad == "offset" else 0,
            raw_rng=streams[0],
            calibration_rng=streams[1],
            fit_rng=streams[2],
        )
    assert before == [json.dumps(s.bit_generator.state, sort_keys=True) for s in streams]
