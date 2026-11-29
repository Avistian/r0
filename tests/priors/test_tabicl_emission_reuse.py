"""One full population replay per public emission, with no cross-call trust cache."""

from typing import Any

import pytest
import torch

from r0.modules import priors as p


@pytest.fixture(scope="module")
def addressed():
    return p.sample_tabicl_addressed_mlp(
        p.TabICLFixedMLPRequest(
            p.TabICLAddressing(0),
            p.LinearRecipe(
                rows=16, context_rows=8, features=2, signal_features=2, active_features=2
            ),
            4,
        ),
        task_id=0,
        episode_seed=0,
    )


@pytest.mark.parametrize("level", ["population", "scalar", "converted", "addressed"])
def test_public_emission_replays_population_once(
    addressed: p.TabICLAddressedMLP, level: str, monkeypatch: pytest.MonkeyPatch
):
    import r0.modules.priors.lib.tabicl_population_network as module

    recipes = {
        "population": addressed.recipe.source.population,
        "scalar": addressed.recipe.source,
        "converted": addressed.recipe,
        "addressed": addressed,
    }
    original = module.realize_population_network
    calls: list[int] = []

    def counted(*args: Any, **kwargs: Any):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(module, "realize_population_network", counted)
    task = p.generate_task(recipes[level], seed=0, task_id=0)
    assert task.inputs.shape[0] == 16
    assert len(calls) == 1


def test_public_boundary_revalidates_mutated_source(addressed: p.TabICLAddressedMLP):
    population = addressed.recipe.source.population
    saved = population.values
    changed = ((saved[0][0] + 0.1, *saved[0][1:]), *saved[1:])
    object.__setattr__(population, "values", changed)
    try:
        with pytest.raises(ValueError, match="replay"):
            p.generate_task(addressed, seed=0, task_id=0)
    finally:
        object.__setattr__(population, "values", saved)
    assert p.generate_task(addressed, seed=0, task_id=0).inputs.shape == (16, 4)


def test_emitted_tensors_are_not_reused_across_calls(addressed: p.TabICLAddressedMLP):
    first = p.generate_task(addressed, seed=0, task_id=0)
    expected = first.inputs.clone()
    first.inputs.add_(100)
    second = p.generate_task(addressed, seed=0, task_id=0)
    assert torch.equal(second.inputs, expected)
    assert first.inputs.data_ptr() != second.inputs.data_ptr()
