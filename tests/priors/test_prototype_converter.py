"""Independent vector oracles and replay custody for nearest-prototype categories."""

import json
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pytest
import torch
from numpy.typing import NDArray

from r0.modules import priors as p
from r0.modules.priors.lib.categorical_converter_plans import sample_categorical_converter
from r0.modules.priors.lib.converter_intervention import forced_emission


def test_literal_centers_choose_categories_but_embeddings_feed_descendants():
    converter = p.PrototypeCategoricalConverter(
        "cat",
        0,
        2,
        ("a", "b"),
        "prototype_embed",
        ((0.0, 0.0), (4.0, 0.0)),
        embeddings=((10.0, -2.0), (-3.0, 7.0)),
    )
    values = torch.tensor([[0.0, 1.0], [4.0, 1.0], [2.0, 0.0]], dtype=torch.float64)
    emission = converter.apply(values)
    assert emission.categories.numpy().tolist() == [0, 1, 0]
    assert emission.state.numpy().tolist() == [[10.0, -2.0], [-3.0, 7.0], [10.0, -2.0]]
    assert (emission.state @ torch.tensor([2.0, 3.0], dtype=torch.float64)).numpy().tolist() == [
        14,
        15,
        14,
    ]
    changed = replace(converter, embeddings=((100.0, 0.0), (200.0, 0.0))).apply(values)
    assert torch.equal(changed.categories, emission.categories)
    assert not torch.equal(changed.state, emission.state)
    for location in ("capture", "representation_and_capture"):
        forced = forced_emission(
            converter, p.ConverterHardIntervention(0, "cat", "b", location), values, emission
        )
        assert forced.categories.numpy().tolist() == [1, 1, 1]
        expected = emission.state if location == "capture" else values.new_tensor([[-3, 7]] * 3)
        assert torch.equal(forced.state, expected)


def fit(
    prior: p.PrototypeConverterPrior,
    engine: type[np.random.BitGenerator],
    values: NDArray[np.float64],
):
    context = p.JointSamplingContext(np.random.default_rng(2))
    plan = sample_categorical_converter(
        context, "category", vocabulary=("a", "b", "c"), calibration_rows=5, prior=prior
    )
    return p.fit_batch_categorical_converter(
        plan,
        context.freeze(),
        values,
        name="cat",
        identity="actual-rows",
        raw_rng=np.random.Generator(engine(31)),
        calibration_rng=np.random.default_rng(32),
        fit_rng=np.random.default_rng(33),
    )


@pytest.mark.parametrize(
    "engine",
    [np.random.PCG64, np.random.PCG64DXSM, np.random.Philox, np.random.SFC64, np.random.MT19937],
)
@pytest.mark.parametrize("law", ["normal", "uniform", "laplace", "student_t"])
def test_independent_vectors_numpy_oracle_and_full_replay(
    engine: type[np.random.BitGenerator], law: str
):
    prior = p.PrototypeConverterPrior(
        width=4,
        center_law=law,
        embedding_law=law,
        center_mean=2.0,
        center_scale=3.0,
        embedding_mean=-5.0,
        embedding_scale=0.5,
    )
    values = np.arange(20, dtype=np.float64).reshape(5, 4)
    result = fit(prior, engine, values)
    oracle = np.random.Generator(engine(31))

    def draw():
        if law == "normal":
            return oracle.normal(size=(3, 4))
        if law == "uniform":
            return oracle.uniform(-1, 1, size=(3, 4))
        if law == "student_t":
            return oracle.standard_t(3, size=(3, 4))
        u = oracle.uniform(-0.5, 0.5, size=(3, 4))
        return -np.sign(u) * np.log1p(-2 * np.abs(u))

    converter = result.realization.converter
    assert isinstance(converter, p.PrototypeCategoricalConverter)
    np.testing.assert_array_equal(converter.representatives, 2 + 3 * draw())
    np.testing.assert_array_equal(converter.embeddings, -5 + 0.5 * draw())
    other = fit(prior, engine, values + 10000)
    assert other.realization.converter == converter
    assert other.realization.calibration != result.realization.calibration
    encoded = json.loads(json.dumps(asdict(result)))
    assert p.batch_categorical_fit_from_dict(encoded) == result
    encoded["realization"]["converter"]["embeddings"][0][0] += 1
    with pytest.raises(ValueError, match="replay"):
        p.batch_categorical_fit_from_dict(encoded)


def test_gamma_graph_archive_with_independent_prototypes(tmp_path: Path) -> None:
    from r0.modules import generation as g

    functions = p.JointFunctionPrior(
        functions="lin", matrix=p.JointMatrixPrior(families=("gaussian",))
    )
    template = p.ConvertedGraphRequest(
        p.AttachmentGraphPrior(nodes=2),
        (("a", "b"), ()),
        ("no", "yes"),
        rows=16,
        context_rows=8,
        calibration_rows=16,
        width_prior=p.JointWidthPrior(low=1, high=2),
        function_prior=functions,
        root_prior=p.JointRootPrior(families=("gaussian",), function=functions),
        converter_prior=p.PrototypeConverterPrior(width=4),
        pipeline_prior=p.JointPipelinePrior(
            channel_importance=False,
            l2_normalization=False,
            converter=p.JointNumericalConverterPrior(
                allow_kumaraswamy=False, allow_activation=False
            ),
        ),
    )
    count = p.GammaCardinalityPrior(2.0, 2.0, 8)
    graph = p.sample_gamma_converted_graph(
        p.GammaConvertedRequest(template, (count, None), count),
        cardinality_rng=np.random.default_rng(0),
        named_rng=np.random.default_rng(1),
        raw_rng=np.random.default_rng(2),
        calibration_rng=np.random.default_rng(3),
        fit_rng=np.random.default_rng(4),
    )
    task = p.generate_task(graph, seed=3, task_id=9)
    path = tmp_path / "prototypes.zip"
    g.save_group(path, [(9, task)], max_bytes=20_000_000)
    loaded = next(g.load_group(path))
    restored = p.recipe_from_dict(json.loads(loaded.recipe_json)["recipe"])
    assert restored == graph
    replay = p.generate_task(restored, seed=3, task_id=9)
    assert torch.equal(replay.inputs, loaded.inputs)
    assert torch.equal(replay.targets, loaded.targets)
    assert p.explain_generation(loaded, [15, 0, 15])["rows"] == [15, 0, 15]


def test_failed_embedding_draw_rolls_back_all_caller_streams(monkeypatch: pytest.MonkeyPatch):
    import r0.modules.priors.lib.prototype_converter_sampling as module

    prior = p.PrototypeConverterPrior(width=4)
    context = p.JointSamplingContext(np.random.default_rng(2))
    plan = sample_categorical_converter(
        context, "category", vocabulary=("a", "b"), calibration_rows=5, prior=prior
    )
    streams = [np.random.default_rng(i) for i in range(3)]
    before = [json.dumps(s.bit_generator.state, sort_keys=True) for s in streams]
    original = module.frozen_matrix
    calls = 0

    def fail_second(values: NDArray[np.float64]):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise ValueError("failure after embedding draw")
        return original(values)

    monkeypatch.setattr(module, "frozen_matrix", fail_second)
    with pytest.raises(ValueError, match="after embedding draw"):
        p.fit_batch_categorical_converter(
            plan,
            context.freeze(),
            np.ones((5, 4)),
            name="cat",
            identity="rows",
            raw_rng=streams[0],
            calibration_rng=streams[1],
            fit_rng=streams[2],
        )
    assert calls == 2
    assert before == [json.dumps(s.bit_generator.state, sort_keys=True) for s in streams]


def test_typed_topology_prototypes_preserve_wide_geometry_and_replay():
    from typed_topology_fixture import request

    controls = request("converted")
    assert controls.converted is not None
    controls = replace(
        controls,
        converted=replace(controls.converted, converter=p.PrototypeConverterPrior(width=7)),
    )
    streams = [np.random.default_rng(130 + i) for i in range(5)]
    sampled = p.sample_typed_topology_graph(
        controls,
        topology_rng=streams[0],
        named_rng=streams[1],
        raw_rng=streams[2],
        calibration_rng=streams[3],
        fit_rng=streams[4],
    )
    assert p.typed_topology_graph_from_dict(asdict(sampled), limits=controls.limits) == sampled
    task = p.generate_task(sampled, seed=751, task_id=701)
    assert p.explain_generation(task, [9, 2, 9], limits=controls.limits)["rows"] == [9, 2, 9]
