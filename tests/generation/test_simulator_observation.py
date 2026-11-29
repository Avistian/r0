"""Simulator drivers replay real source rows and remain checked inside archives."""

import json
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from r0.modules import generation as g
from r0.modules import priors as p
from r0.modules.generation.lib.simulator_observation import bind_simulator_observation
from r0.modules.priors.lib.simulator_driver import (
    SimulatorDriver,
    extract_simulator_driver,
    validate_simulator_driver,
)


def source(seed: int = 17):
    root = p.FunctionalCausalNode(
        (),
        p.FrozenLinearFunction(((1.0,), (2.0,))),
        p.JointRootBase("gaussian", 1),
    )
    child = p.FunctionalCausalNode((0,), p.FrozenLinearFunction(((1.0, 1.0),)))
    recipe = p.FunctionalCausalRecipe(
        p.LinearRecipe(rows=32, context_rows=16, features=1, signal_features=1, active_features=1),
        (root, child),
        ((0, 0),),
        ((1, 0),),
    )
    return p.generate_task(recipe, seed=seed, task_id=5)


def test_hidden_channel_matches_independent_equation_and_archive(tmp_path: Path):
    task = source()
    driver = SimulatorDriver("readout-0", 1)
    values, receipt = extract_simulator_driver(task, driver)
    torch.testing.assert_close(values, task.inputs[:, 0] * 2, rtol=0, atol=0)
    validate_simulator_driver(task, values, receipt)
    observation = bind_simulator_observation(
        task,
        driver,
        {
            "plan": {"mode": "mnar-latent", "columns": [0], "slope": 2.0},
        },
    )
    observed = observation.apply(task, p.CausalLimits())
    path = tmp_path / "observed.zip"
    g.save_group(path, [(5, observed)], max_bytes=8_000_000)
    loaded = next(g.load_group(path))
    restored = p.restore_observation_source(loaded)
    torch.testing.assert_close(restored.inputs, task.inputs, rtol=0, atol=0)
    assert loaded.observation_truth is not None
    assert loaded.observation_truth.driver is not None
    with pytest.raises(ValueError, match="source replay"):
        replace(
            loaded,
            observation_truth=replace(
                loaded.observation_truth,
                driver=loaded.observation_truth.driver + 1,
            ),
        )


def test_changed_source_or_values_rejected():
    task = source()
    values, receipt = extract_simulator_driver(task, SimulatorDriver("root-0", 0))
    for altered in (values + 1, values.flip(0), values.to(torch.float32)):
        with pytest.raises(ValueError, match="source replay"):
            validate_simulator_driver(task, altered, receipt)
    with pytest.raises(ValueError, match="source replay"):
        validate_simulator_driver(source(18), values, receipt)
    with pytest.raises(ValueError, match="inputs differ"):
        extract_simulator_driver(replace(task, inputs=task.inputs + 1), SimulatorDriver("root-0"))


def test_descriptor_errors_and_unknown_stages():
    for node in ("targets", "inputs", "signal", ""):
        with pytest.raises(ValueError, match="invalid simulator driver"):
            SimulatorDriver(node)
    for driver in (SimulatorDriver("root-99"), SimulatorDriver("root-0", 100)):
        with pytest.raises(ValueError, match="missing"):
            extract_simulator_driver(source(), driver)


@pytest.mark.parametrize("name", ["marginal-observations", "latent-confounding"])
def test_pipeline_templates_can_use_simulator_driver(name: str):
    template = json.loads(Path(f"configs/generation/{name}-cpu.json").read_text())["observation"]
    template["plan"] = {"mode": "mnar-latent", "columns": [0]}
    # These examples have multi-column operators; use only their target stages here.
    template = {
        k: v for k, v in template.items() if k in ("plan", "target_noise", "target_transform")
    }
    request = bind_simulator_observation(source(), SimulatorDriver("readout-0", 1), template)
    observed = request.apply(source(), p.CausalLimits())
    assert observed.observation_truth is not None
    assert observed.observation_truth.driver is not None


def test_guarded_policy_reconstructs_each_source_and_resumes(tmp_path: Path):
    from dataclasses import asdict

    from r0.modules.generation.lib.requests import generate_requested

    task = source()
    recipe = p.recipe_from_dict(json.loads(task.recipe_json)["recipe"])
    policy = g.SimulatorObservationRequest(
        SimulatorDriver("readout-0", 1),
        json.dumps({"plan": {"mode": "mnar-latent", "columns": [0]}}),
    )
    request = g.RunRequest(
        recipe,
        seed=17,
        count=2,
        max_seconds=60,
        max_bytes=8_000_000,
        group_size=1,
        observation=policy,
    )
    assert g.request_from_dict(asdict(request)) == request
    plan = g.CoveragePlan(
        (g.CoverageStratum("simulator", replace(request, count=1)),), 2, require_fresh=False
    )
    assert g.coverage_plan_from_json(plan.to_json()).to_json() == plan.to_json()
    first = generate_requested(request, 0)
    second = generate_requested(request, 1)
    assert first.observation_truth is not None
    assert second.observation_truth is not None
    assert first.observation_truth.driver is not None
    assert second.observation_truth.driver is not None
    assert not torch.equal(first.observation_truth.driver, second.observation_truth.driver)
    result = g.run_guarded(request, tmp_path)
    assert result.returncode == 0, result.stderr
    resumed = g.run_guarded(request, tmp_path)
    assert resumed.returncode == 0, resumed.stderr
    assert resumed.summary is not None
    assert resumed.summary["generated"] == 0
    changed = replace(request, observation=replace(policy, driver=SimulatorDriver("root-0")))
    assert g.run_guarded(changed, tmp_path).returncode != 0


@pytest.mark.parametrize("family", ["native", "vector"])
def test_native_equation_driver_matches_root_oracle(family: str):
    equation = p.FunctionalCausalNode(
        (),
        p.FrozenLinearFunction(((3.0,),)),
        p.JointRootBase("gaussian", 1),
    )
    shape = p.LinearRecipe(
        rows=16, context_rows=8, features=1, signal_features=1, active_features=1
    )
    child = p.FunctionalCausalNode((0,), p.FrozenLinearFunction(((2.0,),)))
    if family == "native":
        recipe = p.NativeCausalRecipe(
            shape, (p.NativeCausalNode(equation), p.NativeCausalNode(child)), ((0, 0),), (1, 0)
        )
    else:
        recipe = p.NativeVectorRecipe(
            shape,
            (
                p.NativeVectorNode(equation, (p.VariableDomain(),)),
                p.NativeVectorNode(child, (p.VariableDomain(),)),
            ),
            ((0, 0),),
            (1, 0),
        )
    task = p.generate_task(recipe, seed=19, task_id=3)
    values, receipt = extract_simulator_driver(task, SimulatorDriver("function-0"))
    torch.testing.assert_close(values, task.inputs[:, 0], rtol=0, atol=0)
    validate_simulator_driver(task, values, receipt)


@pytest.mark.parametrize("family", ["converted", "network"])
def test_additional_simulator_families_replay_literal_channel(family: str):
    shape = p.LinearRecipe(
        rows=16, context_rows=8, features=1, signal_features=1, active_features=1
    )
    if family == "converted":
        root = p.ConvertedCausalNode(
            p.FunctionalCausalNode(
                (), p.FrozenLinearFunction(((1.0,),)), p.JointRootBase("gaussian", 1)
            )
        )
        child = p.ConvertedCausalNode(
            p.FunctionalCausalNode((0,), p.FrozenLinearFunction(((2.0,),)))
        )
        recipe = p.ConvertedCausalRecipe(
            shape,
            (root, child),
            (p.ConvertedReadout(0, channel=0),),
            p.ConvertedReadout(1, channel=0),
        )
        node, multiplier = "function-1", 2.0
    else:
        function = p.FrozenNetworkFunction(
            1, (p.NetworkBlock((0,), (p.NetworkAffine(((3.0,),), (0.0,)),)),)
        )
        recipe = p.NetworkRecipe(shape, function)
        node, multiplier = "network-block-1-state", 3.0
    task = p.generate_task(recipe, seed=11, task_id=1)
    values, provenance = extract_simulator_driver(task, SimulatorDriver(node))
    torch.testing.assert_close(values, task.inputs[:, 0] * multiplier, rtol=0, atol=0)
    validate_simulator_driver(task, values, provenance)
