"""Layer-input calibration custody and activation-before-affine composition."""

import copy
import json
from dataclasses import asdict, replace
from typing import Any

import numpy as np
import pytest
import torch

from r0.modules import priors as p
from r0.modules.priors.lib.functional_causal_evaluation import (
    evaluate_functional_prefix,
    functional_rng,
)
from r0.modules.priors.lib.functional_prefix import FunctionalPrefix
from r0.modules.priors.lib.tabicl_sequential import compile_tabicl_calibrated_network


def source():
    function = p.FrozenNetworkFunction(
        2,
        (
            p.NetworkBlock(
                (0,),
                (
                    p.NetworkAffine(
                        ((2.0, -1.0), (0.5, 3.0), (1.0, 0.2)), (0.3, -0.5, 0.2), placement="before"
                    ),
                ),
            ),
            p.NetworkBlock(
                (1,),
                (
                    p.NetworkAffine(
                        ((1.0, 2.0, -0.5), (0.3, -1.0, 2.0)), (0.1, -0.2), placement="before"
                    ),
                ),
            ),
            p.NetworkBlock((2,), (p.NetworkAffine(((1.0, -2.0),), (0.7,), placement="before"),)),
        ),
    )
    task = p.LinearRecipe(rows=16, context_rows=8, features=2, signal_features=2, active_features=2)
    return p.NetworkRecipe(task, function)


def compile_graph(rng: np.random.Generator, *, noise: float = 0.0, **kwargs: Any):
    return compile_tabicl_calibrated_network(
        source(),
        p.NetworkInnovationPlan(
            (
                None,
                p.NetworkInnovationStage((0.0, 0.0), (noise, noise)),
                p.NetworkInnovationStage((0.0,), (noise,)),
            ),
            profile="tabicl-9530bd6-placement",
        ),
        calibration_seed=71,
        calibration_task_id=2**54 + 1,
        calibration_rows=32,
        rng=rng,
        **kwargs,
    )


def test_affine_order_against_numpy_oracle_and_frozen_roundtrip():
    seed = next(s for s in range(1000) if np.random.default_rng(s).integers(18) == 0)
    graph = compile_graph(
        np.random.default_rng(seed), scale=False, diverse=False, random_functions=False
    )
    assert [i for i, n in enumerate(graph.nodes) if n.pipeline] == [2, 5]
    assert graph.target == ((7, 0),)
    values = evaluate_functional_prefix(
        FunctionalPrefix(graph.nodes, 16), rng=lambda *k: functional_rng(81, 9, *k)
    ).states
    x = values[0].numpy()
    first = x @ np.array([[2.0, 0.5, 1.0], [-1.0, 3.0, 0.2]]) + [0.3, -0.5, 0.2]
    second = np.tanh(first) @ np.array([[1.0, 0.3], [2.0, -1.0], [-0.5, 2.0]]) + [0.1, -0.2]
    expected = np.tanh(second) @ np.array([[1.0], [-2.0]]) + 0.7
    np.testing.assert_allclose(values[-1].numpy(), expected, rtol=1e-12, atol=1e-12)
    restored = p.recipe_from_dict(json.loads(json.dumps(asdict(graph))))
    assert restored == graph
    task = p.generate_task(restored, seed=81, task_id=9)
    assert p.explain_generation(task, [15, 0, 15])["signal_max_error"] < 1e-12


@pytest.mark.parametrize("engine", [np.random.PCG64, np.random.Philox])
def test_calibration_uses_previous_activation_and_noise(engine: type[np.random.BitGenerator]):
    graph = compile_graph(np.random.Generator(engine(0)), noise=0.7)
    values = evaluate_functional_prefix(
        FunctionalPrefix(graph.nodes, 32), rng=lambda *k: functional_rng(71, 2**54 + 1, *k)
    ).states
    for pipeline_index, input_index in ((2, 1), (5, 4)):
        pipeline = graph.nodes[pipeline_index].pipeline
        assert pipeline is not None
        standard = pipeline.stages[0]
        assert isinstance(standard, p.CalibratedStandardization)
        expected = p.calibrate_standardization(
            values[input_index].numpy(), calibration_id=standard.calibration_id, profile="tabicl"
        )
        assert standard == expected
    assert not torch.allclose(values[3].mean(0), values[4].mean(0))
    assert not torch.allclose(values[1], values[2])


def test_late_calibration_failure_rolls_back_all_activation_draws(monkeypatch: pytest.MonkeyPatch):
    from r0.modules.priors.lib import tabicl_sequential

    actual = tabicl_sequential.realize_tabicl_layer
    count = 0

    def fail_second(*args: Any, **kwargs: Any):
        nonlocal count
        count += 1
        if count == 2:
            raise ValueError("injected second layer failure")
        return actual(*args, **kwargs)

    monkeypatch.setattr(tabicl_sequential, "realize_tabicl_layer", fail_second)
    rng = np.random.default_rng(0)
    before = copy.deepcopy(rng.bit_generator.state)
    with pytest.raises(ValueError, match="injected second"):
        compile_graph(rng)
    assert rng.bit_generator.state == before


def test_rejects_preexisting_nonlinear_blocks():
    base = source()
    block = base.function.blocks[1]
    changed = replace(
        block, experts=(replace(block.experts[0], activation=p.CausalActivation("tanh")),)
    )
    base = replace(
        base,
        network=replace(
            base.function, blocks=(base.function.blocks[0], changed, base.function.blocks[2])
        ),
    )
    rng = np.random.default_rng(2)
    before = copy.deepcopy(rng.bit_generator.state)
    with pytest.raises(ValueError, match="unactivated"):
        compile_tabicl_calibrated_network(
            base,
            p.NetworkInnovationPlan((None, None, None), profile="tabicl-9530bd6-placement"),
            calibration_seed=1,
            calibration_task_id=1,
            calibration_rows=16,
            rng=rng,
        )
    assert before == rng.bit_generator.state


def test_weighted_factory_is_used_without_legacy_type_draws():
    from r0.modules.priors.lib.tabicl_activation_choice import (
        choose_tabicl_layer_types,
        sample_tabicl_activation_choice,
    )

    choice = sample_tabicl_activation_choice(np.random.default_rng(28), random_functions=False)
    expected = choose_tabicl_layer_types(choice, 2, rng=np.random.default_rng(7))
    rng = np.random.default_rng(7)
    graph = compile_graph(rng, choice=choice, random_functions=False, scale=False)
    actual = tuple(n.pipeline.stages[-1].kind for n in graph.nodes if n.pipeline)
    assert actual == expected
    oracle = np.random.default_rng(7)
    choose_tabicl_layer_types(choice, 2, rng=oracle)
    assert rng.bit_generator.state == oracle.bit_generator.state


def test_weighted_compiler_rejects_mismatched_catalog():
    from r0.modules.priors.lib.tabicl_activation_choice import sample_tabicl_activation_choice

    choice = sample_tabicl_activation_choice(np.random.default_rng(28), diverse=False)
    rng = np.random.default_rng(7)
    before = copy.deepcopy(rng.bit_generator.state)
    with pytest.raises(ValueError, match="catalog"):
        compile_graph(rng, choice=choice)
    assert rng.bit_generator.state == before
