"""Public subgroup equations, source custody and explicit categorical output."""

from typing import Any, cast

import numpy as np
import torch

from r0.modules import priors as p


def test_literal_group_intercept_and_interaction_keep_absent_group():
    plan = p.SubgroupObservationPlan(
        column=1,
        weights=(0, 1),
        intercepts=(3.0, 5.0),
        interaction_columns=(0,),
        interaction_weights=((1.0,), (2.0,)),
    )
    x = torch.tensor([[1.0, 99.0], [2.0, 99.0], [3.0, 99.0], [4.0, 99.0]], dtype=torch.float64)
    y = torch.full((4,), 10.0, dtype=torch.float64)
    observed, labels, schema, receipt = p.apply_subgroup_observation(
        plan, x, y, rng=np.random.default_rng(7), task_type="regression"
    )
    assert cast(Any, observed).tolist() == [[1.0, 1.0], [2.0, 1.0], [3.0, 1.0], [4.0, 1.0]]
    assert cast(Any, labels).tolist() == [17.0, 19.0, 21.0, 23.0]
    assert schema[1].kind == "categorical"
    assert schema[1].vocabulary == ("group-0", "group-1")
    assert receipt["counts"] == [0, 4]
    assert cast(Any, x[:, 1]).tolist() == [99.0] * 4
    assert cast(Any, y).tolist() == [10.0] * 4


def test_ordered_subgroups_restore_original_source_and_reject_corruption():
    from dataclasses import replace

    import pytest

    source = p.generate_linear(
        p.LinearRecipe(rows=16, context_rows=8, features=3, signal_features=2, active_features=2),
        seed=5,
        task_id=2,
    )
    sequence = p.ObservationSequence(
        (
            p.SubgroupObservationStage(
                p.SubgroupObservationPlan(column=2, weights=(1, 3), intercepts=(-2.0, 3.0))
            ),
        )
    )
    observed = p.observe_sequence(source, sequence, seed=7)
    p.validate_observation_sequence(observed)
    restored = p.restore_observation_source(observed)
    torch.testing.assert_close(restored.inputs, source.inputs, rtol=0, atol=0)
    torch.testing.assert_close(restored.targets, source.targets, rtol=0, atol=0)
    assert observed.target_origin == "observed-target-v1"
    assert observed.feature_schema[2].kind == "categorical"
    with pytest.raises(ValueError, match="output tensors"):
        replace(observed, targets=observed.targets + 1)


def test_projection_and_volatility_follow_retained_independent_draws():
    plan = p.SubgroupObservationPlan(
        column=1, weights=(1, 3), projection_scale=0.5, shock_scales=(0.2, 0.8)
    )
    inputs = torch.zeros((4, 2), dtype=torch.float64)
    targets = torch.zeros(4, dtype=torch.float64)
    reference = np.random.default_rng(37)
    tickets = reference.integers(4, size=4)
    projection = reference.standard_normal(2)
    shocks = reference.standard_normal(4)
    groups = [0 if ticket == 0 else 1 for ticket in tickets]
    expected = [
        0.5 * projection[g] + (0.2 if g == 0 else 0.8) * shocks[i] for i, g in enumerate(groups)
    ]
    x, y, _, receipt = p.apply_subgroup_observation(
        plan, inputs, targets, rng=np.random.default_rng(37), task_type="regression"
    )
    assert cast(Any, x[:, 1]).tolist() == groups
    torch.testing.assert_close(y, torch.tensor(expected), rtol=0, atol=0)
    assert receipt["tickets"] == tickets.tolist()
    assert receipt["raw_projection"] == projection.tolist()
    changed, _, _, _ = p.apply_subgroup_observation(
        plan, inputs, targets + 100, rng=np.random.default_rng(37), task_type="regression"
    )
    torch.testing.assert_close(x, changed, rtol=0, atol=0)


def test_late_subgroup_overflow_rolls_back_rng_and_does_not_mutate_source():
    import copy

    import pytest

    rng = np.random.default_rng(7)
    state = copy.deepcopy(rng.bit_generator.state)
    x = torch.tensor([[1e308, 0.0], [1e308, 0.0]], dtype=torch.float64)
    plan = p.SubgroupObservationPlan(
        column=1, weights=(1,), interaction_columns=(0,), interaction_weights=((2.0,),)
    )
    with pytest.raises(p.NumericalGenerationError, match="subgroup"):
        p.apply_subgroup_observation(
            plan, x, torch.zeros(2, dtype=torch.float64), rng=rng, task_type="regression"
        )
    assert rng.bit_generator.state == state
    assert cast(Any, x[:, 0]).tolist() == [1e308, 1e308]
