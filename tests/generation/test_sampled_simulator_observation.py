"""Regime selection and simulator driver reconstruction keep independent receipts."""

import json
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pytest
import torch

from r0.modules import generation as g
from r0.modules import priors as p
from r0.modules.generation.lib.requests import generate_requested


def request():
    base = g.request_from_dict(
        json.loads(Path("configs/generation/simulator-mnar-cpu.json").read_text())
    )
    regimes: list[g.ObservationRegime] = []
    for node in ("root-0", "readout-0"):
        template = {
            "plan": {"mode": "mnar-latent", "columns": [0], "slope": 1.0},
            "simulator_driver": asdict(g.SimulatorDriver(node, 1)),
        }
        parameter = g.ObservationParameterPrior(
            "slope", (("plan", "slope"),), p.NetworkScalarPrior("uniform", low=0.2, high=2.0)
        )
        regimes.append(g.ObservationRegime(node, json.dumps(template), (parameter,)))
    prior = g.ObservationHyperprior(tuple(regimes), (0.5, 0.5))
    return replace(base, observation=g.SampledObservationRequest(prior), count=2, group_size=1)


def test_sampled_driver_receipt_and_archive(tmp_path: Path):
    specification = request()
    assert isinstance(specification.observation, g.SampledObservationRequest)
    policy, receipt = g.sample_observation_policy(
        specification.observation.prior, rng=np.random.default_rng(7)
    )
    assert isinstance(policy, g.SimulatorObservationRequest)
    assert g.observation_policy_from_sample(receipt) == policy
    assert json.loads(receipt.realized_json)["plan"]["slope"] != 1.0
    # The source-free frozen-request API rejects before consuming caller randomness.
    rng = np.random.default_rng(7)
    before = json.dumps(rng.bit_generator.state)
    with pytest.raises(ValueError, match="sample_observation_policy"):
        g.sample_observation_request(specification.observation.prior, rng=rng)
    assert json.dumps(rng.bit_generator.state) == before
    task = generate_requested(specification, 0)
    assert task.observation_truth is not None
    record = json.loads(task.observation_truth.record_json)
    realized = record["sampling"]["receipt"]["realized_json"]
    driver = g.SimulatorDriver(**json.loads(realized)["simulator_driver"])
    original = generate_requested(replace(specification, observation=None), 0)
    values, _ = g.extract_simulator_driver(original, driver)
    torch.testing.assert_close(task.observation_truth.driver, values, rtol=0, atol=0)
    archive = tmp_path / "sampled.zip"
    g.save_group(archive, [(0, task)], max_bytes=8_000_000)
    restored = specification.observation.validate(next(g.load_group(archive)), p.CausalLimits())
    torch.testing.assert_close(restored.inputs, original.inputs, rtol=0, atol=0)


def test_sampled_driver_guarded_resume(tmp_path: Path):
    specification = request()
    generated = g.run_guarded(specification, tmp_path)
    assert generated.returncode == 0, generated.stderr
    resumed = g.run_guarded(specification, tmp_path)
    assert resumed.returncode == 0, resumed.stderr
    assert resumed.summary is not None
    assert resumed.summary["generated"] == 0


@pytest.mark.parametrize("simulator_mass", [0.0, 1.0])
def test_ordinary_and_simulator_regimes_share_one_prior(simulator_mass: float):
    specification = request()
    assert isinstance(specification.observation, g.SampledObservationRequest)
    simulator = specification.observation.prior.regimes[0]
    ordinary = g.ObservationRegime(
        "ordinary", json.dumps({"plan": {"mode": "mcar", "columns": [0], "probability": 0.3}}), ()
    )
    prior = g.ObservationHyperprior((ordinary, simulator), (1.0 - simulator_mass, simulator_mass))
    policy = g.SampledObservationRequest(prior)
    task = generate_requested(replace(specification, observation=policy), 0)
    restored = policy.validate(task, p.CausalLimits())
    original = generate_requested(replace(specification, observation=None), 0)
    torch.testing.assert_close(restored.inputs, original.inputs, rtol=0, atol=0)
    assert task.observation_truth is not None
    assert (task.observation_truth.driver is not None) == bool(simulator_mass)
