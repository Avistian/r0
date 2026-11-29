"""Driver replay follows population row ownership and actual interventions."""

from pathlib import Path

import pytest
import torch
from gp_root_fixture import gp_root_recipe

from r0.modules import generation as g
from r0.modules import priors as p


@pytest.mark.parametrize("family", ["functional", "native", "vector", "converted"])
def test_gp_bound_root_keeps_original_joint_population(family: str, tmp_path: Path):
    recipe = gp_root_recipe(family)
    task = p.generate_task(recipe, seed=47, task_id=59)
    values, receipt = g.extract_simulator_driver(task, g.SimulatorDriver("gp-binding-0", 1))
    expected = torch.tensor(recipe.source.draw.values, dtype=torch.float64)[:, 1]
    torch.testing.assert_close(values, expected, rtol=0, atol=0)
    g.validate_simulator_driver(task, values, receipt)
    observation = g.bind_simulator_observation(
        task,
        g.SimulatorDriver("gp-binding-0", 1),
        {
            "plan": {"mode": "mnar-latent", "columns": [0]},
        },
    )
    observed = observation.apply(task, p.CausalLimits())
    path = tmp_path / "gp.zip"
    g.save_group(path, [(59, observed)], max_bytes=16_000_000)
    loaded = next(g.load_group(path))
    assert loaded.observation_truth is not None
    torch.testing.assert_close(loaded.observation_truth.driver, expected, rtol=0, atol=0)


def test_intervention_driver_uses_post_intervention_state():
    base = gp_root_recipe("functional").base
    pair = p.generate_causal_pair(
        base, interventions=(p.HardIntervention(0, (1,), (7.0,)),), seed=47, task_id=59
    )
    before, _ = g.extract_simulator_driver(pair.before, g.SimulatorDriver("readout-0", 1))
    after, receipt = g.extract_simulator_driver(
        pair.after, g.SimulatorDriver("intervention-0-state", 1)
    )
    assert not torch.equal(before, after)
    torch.testing.assert_close(after, torch.full((16,), 7.0, dtype=torch.float64), rtol=0, atol=0)
    g.validate_simulator_driver(pair.after, after, receipt)


def test_row_owned_population_driver_preserves_ancestor_rows(tmp_path: Path):
    ancestors = gp_root_recipe("functional").base
    assert isinstance(ancestors, p.FunctionalCausalRecipe)
    plan = p.RecursiveForestPlan(
        input_width=2,
        estimators=2,
        min_depth=1,
        max_depth=1,
        leaf_mean=(0.0,),
        leaf_scale=(1.0,),
        lifecycle="fresh-forest-per-row",
        populations=16,
    )
    request = p.RecursivePopulationRequest(ancestors, ((1, 0), (0, 1)), plan)
    recipe = p.realize_recursive_population(request, seed=13, task_id=7)
    task = p.generate_task(recipe, seed=13, task_id=7)
    values, receipt = g.extract_simulator_driver(task, g.SimulatorDriver("population-state-1"))
    torch.testing.assert_close(values, 2 * task.inputs[:, 0] - task.inputs[:, 1], rtol=0, atol=0)
    g.validate_simulator_driver(task, values, receipt)
    bound = g.bind_simulator_observation(
        task,
        g.SimulatorDriver("population-state-1"),
        {
            "plan": {"mode": "mnar-latent", "columns": [0]},
        },
    )
    path = tmp_path / "population.zip"
    g.save_group(path, [(7, bound.apply(task, p.CausalLimits()))], max_bytes=16_000_000)
    loaded = next(g.load_group(path))
    assert loaded.observation_truth is not None
    torch.testing.assert_close(loaded.observation_truth.driver, values, rtol=0, atol=0)


@pytest.mark.parametrize("mode", ["matched", "population"])
@pytest.mark.parametrize("calibrated", [False, True])
def test_gp_intervention_driver_uses_query_population(mode: str, calibrated: bool):
    original = gp_root_recipe("functional")
    base = (
        p.calibrate_gp_root_dag(
            original, calibration_rows=32, calibration_seed=61, calibration_task_id=67
        )
        if calibrated
        else original
    )
    change = p.CausalInterventionRecipe(
        original.base,
        (p.SoftIntervention(1, function=p.FrozenLinearFunction(((-1.0, 4.0),))),),
        mode=mode,
        population=11,
    )
    recipe = p.intervene_gp_root_dag(base, change)
    task = p.generate_task(recipe, seed=47, task_id=59)
    values, receipt = g.extract_simulator_driver(task, g.SimulatorDriver("gp-population", 1))
    expected = torch.tensor(recipe.population.draw.values, dtype=torch.float64)[:, 1]
    torch.testing.assert_close(values, expected, rtol=0, atol=0)
    assert len(values) == 16  # The separate calibration population has 32 rows.
    g.validate_simulator_driver(task, values, receipt)
