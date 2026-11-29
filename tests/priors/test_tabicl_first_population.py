"""Actual first-table roots propagate through calibration without iid replacement."""

import copy
import json
from dataclasses import asdict, replace

import numpy as np
import pytest
import torch

from r0.modules import priors as p
from r0.modules.priors.lib.functional_causal_evaluation import (
    evaluate_functional_prefix,
    functional_rng,
)
from r0.modules.priors.lib.functional_prefix import FunctionalPrefix
from r0.modules.priors.lib.root_populations import RootPopulations
from r0.modules.priors.lib.tabicl_sequential import compile_tabicl_calibrated_network


def source():
    blocks = tuple(
        p.NetworkBlock((i,), (p.NetworkAffine(((2.0,),), (1.0,), placement="before"),))
        for i in range(3)
    )
    return p.NetworkRecipe(
        p.LinearRecipe(rows=16, context_rows=4, features=1, signal_features=1, active_features=1),
        p.FrozenNetworkFunction(1, blocks),
    )


def population():
    return RootPopulations(
        ((0, tuple((float(i * i),) for i in range(16))),),
        "first-table",
        tuple(range(16)),
        ((0, (0,)),),
    )


def build(context: RootPopulations | None, rng: np.random.Generator):
    return compile_tabicl_calibrated_network(
        source(),
        p.NetworkInnovationPlan(
            (None, p.NetworkInnovationStage((0.0,), (0.2,)), None),
            profile="tabicl-9530bd6-placement",
        ),
        calibration_seed=17,
        calibration_task_id=23,
        calibration_rows=16,
        rng=rng,
        root_populations=context,
        calibration_lifecycle="first-population",
    )


@pytest.mark.parametrize(
    "activation_seed",
    [0, next(s for s in range(1000) if np.random.default_rng(s).integers(56) == 18)],
)
def test_first_population_statistics_include_actual_roots_and_noise(activation_seed: int):
    context = population()
    graph = build(context, np.random.default_rng(activation_seed))
    values = evaluate_functional_prefix(
        FunctionalPrefix(graph.nodes, 16),
        rng=lambda *k: functional_rng(17, 23, *k),
        root_populations=context,
    ).states
    torch.testing.assert_close(
        values[0], torch.tensor(context.populations[0][1], dtype=torch.float64)
    )
    torch.testing.assert_close(values[1], values[0] * 2 + 1)
    for index in (2, 5):
        pipeline = graph.nodes[index].pipeline
        assert pipeline is not None
        standards = [s for s in pipeline.stages if isinstance(s, p.CalibratedStandardization)]
        assert standards
        assert all(
            s.calibration_version == "tabicl-first-population-standardization-v1" for s in standards
        )
        standard = standards[0]
        expected = p.calibrate_standardization(
            values[index - 1].numpy(),
            calibration_id=standard.calibration_id,
            profile="tabicl-first-population",
        )
        assert standard == expected
    assert p.recipe_from_dict(json.loads(json.dumps(asdict(graph)))) == graph
    changed = replace(context, populations=((0, tuple((float(i),) for i in range(16))),))
    other = build(changed, np.random.default_rng(activation_seed))
    assert other.nodes[2].pipeline != graph.nodes[2].pipeline


@pytest.mark.parametrize(
    "bad",
    [
        replace(population(), row_ids=(0,) * 16),
        replace(population(), populations=((1, population().populations[0][1]),)),
        replace(population(), source_columns=((0, (0, 1)),)),
        replace(population(), populations=((0, ((float("nan"),),) * 16),)),
    ],
)
def test_malformed_population_fails_before_activation_rng(bad: RootPopulations):
    rng = np.random.default_rng(3)
    before = copy.deepcopy(rng.bit_generator.state)
    with pytest.raises(ValueError, match="population|root|metadata"):
        build(bad, rng)
    assert before == rng.bit_generator.state


def test_first_population_requires_explicit_complete_roots():
    with pytest.raises(ValueError, match="complete original"):
        build(None, np.random.default_rng(3))


def test_external_prefix_does_not_draw_root_rng():
    prefix = FunctionalPrefix(source().runtime.nodes[:1], 16)

    def fail(*keys: object):
        assert keys[0] != "root-base", "external root must not consume an iid root draw"
        return functional_rng(17, 23, *keys)

    values = evaluate_functional_prefix(prefix, rng=fail, root_populations=population())
    assert values.states[0].shape == (16, 1)
