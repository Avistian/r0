"""Subgroup binding, scalar geometry and atomic multi-stream failures."""

import json
from dataclasses import asdict, replace
from typing import Any

import numpy as np
import pytest
import torch

from r0.modules import priors as p
from r0.modules.priors.lib.generator_snapshot import snapshot_generator
from r0.modules.priors.lib.tabicl_scalar_mlp import sample_tabicl_scalar_mlp


def controls(index: int = 1, *, causal: bool = False):
    group = p.sample_tabicl_group_prior(0, rng=np.random.default_rng(41), is_causal=causal)
    return p.sample_tabicl_subgroup(group, index, rng=np.random.default_rng(index))


def streams() -> dict[str, Any]:
    return {
        key + "_rng": np.random.default_rng(i + 100)
        for i, key in enumerate(
            ("named", "weight", "noise", "root_model", "root_selection", "population", "activation")
        )
    }


def task():
    return p.LinearRecipe(rows=16, context_rows=8, features=2, signal_features=2, active_features=2)


@pytest.mark.parametrize("index", [1, 2, 3])
def test_subgroup_laws_reach_scalar_population(index: int):
    subgroup = controls(index)
    result = sample_tabicl_scalar_mlp(subgroup, task(), seed=33, task_id=42, **streams())
    restored = p.tabicl_scalar_mlp_from_dict(json.loads(json.dumps(asdict(result))))
    assert restored == result
    damaged = json.loads(json.dumps(asdict(result)))
    damaged["innovations"]["plan"]["stages"][1]["scales"][0] += 1.0
    with pytest.raises(ValueError, match="noise statistics archive differs"):
        p.tabicl_scalar_mlp_from_dict(damaged)
    pop = restored.population
    function = pop.source.function
    assert function.input_width == 2
    assert function.output_width == 1
    assert isinstance(pop.source.network, p.SampledNetwork)
    assert len(function.blocks) == int(subgroup.value("num_layers")) + 1
    assert all(b.output_width == int(subgroup.value("hidden_dim")) for b in function.blocks[:-1])
    assert pop.source.network.request.dropout == subgroup.dropout
    assert pop.source.network.request.weight_scale == subgroup.value("init_std")
    assert result.innovations.request.scale.low == subgroup.value("noise_std")
    assert result.innovations.request.scale.high == subgroup.value("noise_std")
    assert pop.plan.stages[0] is None
    assert all(stage is not None for stage in pop.plan.stages[1:])
    assert pop.choice == subgroup.group.activation_choice
    output = p.generate_task(pop, seed=33, task_id=42)
    assert output.scores.shape == (16, 1)
    assert torch.isfinite(output.scores).all()
    assert p.generate_task(pop, seed=33, task_id=42).recipe_json == output.recipe_json
    with pytest.raises(ValueError, match="subgroup laws"):
        replace(result, subgroup=controls(2 if index != 2 else 3))


def test_late_failure_restores_all_seven_streams(monkeypatch: pytest.MonkeyPatch):
    import r0.modules.priors.lib.tabicl_scalar_mlp as module

    rngs = streams()
    before = {key: snapshot_generator(value) for key, value in rngs.items()}

    def fail(*args: Any, **kwargs: Any):
        kwargs["activation_rng"].normal(size=7)
        raise ValueError("forced late population failure")

    monkeypatch.setattr(module, "sample_tabicl_population_network", fail)
    with pytest.raises(ValueError, match="forced late"):
        sample_tabicl_scalar_mlp(controls(), task(), seed=33, task_id=42, **rngs)
    assert {key: snapshot_generator(value) for key, value in rngs.items()} == before


@pytest.mark.parametrize(("index", "causal"), [(0, False), (1, True)])
def test_wrong_branch_is_not_silently_substituted(index: int, causal: bool):
    with pytest.raises(ValueError, match="noncausal MLP"):
        sample_tabicl_scalar_mlp(
            controls(index, causal=causal), task(), seed=33, task_id=42, **streams()
        )


def test_class_logits_are_not_substituted_for_scalar_conversion():
    with pytest.raises(ValueError, match="regression carrier"):
        sample_tabicl_scalar_mlp(
            controls(),
            replace(task(), task_type="multiclass", classes=3),
            seed=33,
            task_id=42,
            **streams(),
        )


def test_first_table_standardization_preserves_uncertified_population_moments():
    from r0.modules.priors.lib.calibrated_activations import calibrate_standardization
    from r0.modules.priors.lib.functional_analysis import (
        ChannelCertificate,
        _activation,  # pyright: ignore[reportPrivateUsage]
    )
    from r0.modules.priors.lib.generation_errors import MomentCertificationError

    channels = [ChannelCertificate(frozenset({(0, 0)}), 0.0, False, False)]
    rows = np.array([[1.0], [2.0], [5.0]])
    finite_table = calibrate_standardization(
        rows, calibration_id="finite-table", profile="tabicl-first-population"
    )
    result = _activation(channels, finite_table)
    assert result[0].order == 0.0
    assert result[0].sources == channels[0].sources
    assert not result[0].bounded
    for profile in ("population", "tabicl"):
        independent = calibrate_standardization(rows, calibration_id="independent", profile=profile)
        with pytest.raises(MomentCertificationError, match="finite input second moments"):
            _activation(channels, independent)
