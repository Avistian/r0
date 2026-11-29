"""Pinned logit law and independent layer invocations under one group policy."""

import copy
from dataclasses import asdict

import numpy as np
import pytest
import torch

from r0.modules.priors.lib.tabicl_activation_choice import (
    TabICLActivationChoice,
    choose_tabicl_layer_types,
    sample_tabicl_activation_choice,
)
from r0.modules.priors.lib.tabicl_selector import (
    TABICL_SIMPLE_TYPES,
    sample_tabicl_activation_pipelines,
)


@pytest.mark.parametrize("engine", [np.random.PCG64, np.random.Philox, np.random.MT19937])
@pytest.mark.parametrize("diverse", [False, True])
def test_logit_law_and_independent_factory_oracle(
    engine: type[np.random.BitGenerator], diverse: bool
):
    rng = np.random.Generator(engine(28))
    oracle = np.random.Generator(engine(28))
    count = 56 if diverse else 28
    expected_logits = (1.0, *map(float, oracle.uniform(-5.0, 6.0, count - 1)))
    choice = sample_tabicl_activation_choice(rng, diverse=diverse)
    assert choice.logits == expected_logits
    np.testing.assert_equal(rng.bit_generator.state, oracle.bit_generator.state)
    weights = torch.softmax(torch.tensor(expected_logits, dtype=torch.float32), 0).double().numpy()
    weights /= weights.sum()
    assert choice.probabilities() == tuple(weights)
    pool = TABICL_SIMPLE_TYPES + ("fourier",) * 10
    expected: list[str] = []
    for _ in range(40):
        index = int(oracle.choice(count, p=weights))
        if index >= 28:
            index = int(oracle.integers(28))
        expected.append(pool[index])
    assert choose_tabicl_layer_types(choice, 40, rng=rng) == tuple(expected)
    np.testing.assert_equal(rng.bit_generator.state, oracle.bit_generator.state)
    assert len(set(expected)) > 1  # diverse=False still invokes weighted factory per layer.
    assert TabICLActivationChoice(**asdict(choice)) == choice


def test_weighted_pipeline_integration_retains_policy():
    choice = sample_tabicl_activation_choice(np.random.default_rng(8), random_functions=False)
    before = asdict(choice)
    sample = np.array([[-2.0], [-1.0], [1.0], [2.0]])
    expected = choose_tabicl_layer_types(choice, 8, rng=np.random.default_rng(7))
    pipelines = sample_tabicl_activation_pipelines(
        (sample,) * 8,
        calibration_ids=tuple(f"layer{i}" for i in range(8)),
        rng=np.random.default_rng(7),
        random_functions=False,
        scale=False,
        choice=choice,
    )
    assert tuple(p.stages[-1].kind for p in pipelines) == expected
    assert asdict(choice) == before


def test_catalog_mismatch_does_not_advance_rng():
    choice = sample_tabicl_activation_choice(np.random.default_rng(3), diverse=False)
    rng = np.random.default_rng(2)
    before = copy.deepcopy(rng.bit_generator.state)
    with pytest.raises(ValueError, match="catalog"):
        sample_tabicl_activation_pipelines(
            (np.array([[-1.0], [1.0]]),),
            calibration_ids=("a",),
            rng=rng,
            choice=choice,
        )
    assert before == rng.bit_generator.state


@pytest.mark.parametrize("logits", [(1.0,) * 17, (0.0,) * 18, (1.0,) + (float("nan"),) * 17])
def test_invalid_group_realizations_rejected(logits: tuple[float, ...]):
    with pytest.raises(ValueError, match="meta-choice"):
        TabICLActivationChoice(logits, False, False)
