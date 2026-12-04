"""The offline observation verifier detects emitted values that violate its equations."""

import importlib.util
from pathlib import Path

from r0.modules import generation as g
from r0.modules import priors as p


def load(name: str = "oracle"):

    path = (
        Path(__file__).resolve().parents[1] / "scripts/verify_observation_readiness" / f"{name}.py"
    )
    spec = importlib.util.spec_from_file_location("observation_oracle", path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_affine_oracle_rejects_wrong_values():
    source = p.generate_task(p.LinearRecipe(rows=16, context_rows=8), seed=3, task_id=0)
    request = g.ObservationRequest(
        p.MissingnessPlan("mcar", (0,), probability=0.0),
        measurements=(p.MeasurementStage("affine", (0,), (("scale", -2.0), ("shift", 3.0))),),
    )
    observed = request.apply(source, p.CausalLimits())
    oracle = load()
    assert oracle.compare("affine", source, observed)["passed"]
    observed.inputs[0, 0] += 1
    assert not oracle.compare("affine", source, observed)["passed"]


def test_mcar_oracle_rejects_wrong_mask_probabilities():
    source = p.generate_task(p.LinearRecipe(rows=16, context_rows=8), seed=3, task_id=0)
    request = g.ObservationRequest(p.MissingnessPlan("mcar", (0,), probability=0.25))
    observed = request.apply(source, p.CausalLimits())
    oracle = load()
    assert oracle.compare("mcar", source, observed)["passed"]
    assert observed.observation_truth is not None
    observed.observation_truth.probabilities[0, 0] = 0.9
    assert not oracle.compare("mcar", source, observed)["passed"]


def test_recipe_registry_expands_nested_pep695_aliases():
    registry = load("cases").public_recipe_types()
    assert "LinearRecipe" in registry
    assert "NetworkRecipe" in registry
    assert "SampledNativeGraph" in registry
    assert len(registry) > 40
