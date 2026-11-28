"""Independent component-selection oracle, replay custody and atomic failures."""

import json
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pytest
import torch

from r0.modules import generation as g
from r0.modules import priors as p
from r0.modules.priors.lib.generator_snapshot import snapshot_generator


def mixture() -> p.TargetMixtureNoisePlan:
    return p.TargetMixtureNoisePlan(
        (
            p.TargetNoiseComponent(0.2, -2.0, 0.3),
            p.TargetNoiseComponent(0.25, 1.0, 0.4, "laplace"),
            p.TargetNoiseComponent(0.35, 3.0, 0.5, "student-t", 1.0),
            p.TargetNoiseComponent(0.2, 0.0, 0.0, "point"),
            p.TargetNoiseComponent(0.0, 1e200, 0.0, "point"),
        )
    )


@pytest.mark.parametrize("engine", [np.random.PCG64, np.random.Philox, np.random.SFC64])
def test_mixture_literal_component_oracle_and_stream(engine: type[np.random.BitGenerator]) -> None:
    plan = mixture()
    original = np.linspace(-1, 1, 40)
    rng = np.random.Generator(engine(19))
    oracle = np.random.Generator(engine(19))
    result, probs, receipt = p.draw_target_noise(
        plan, original, classes=0, probabilities=None, rng=rng
    )
    uniforms = oracle.random(40)
    # Literal cutpoints independent of implementation's cumulative array/lookup.
    selected = [0 if u < 0.2 else 1 if u < 0.45 else 2 if u < 0.8 else 3 for u in uniforms]
    expected = original.copy()
    innovations = np.zeros(40)
    for index, (location, scale) in enumerate([(-2, 0.3), (1, 0.4), (3, 0.5), (0, 0)]):
        rows = [i for i, component in enumerate(selected) if component == index]
        n = len(rows)
        draws = (
            oracle.normal(size=n)
            if index == 0
            else oracle.laplace(size=n)
            if index == 1
            else oracle.standard_t(1, size=n)
            if index == 2
            else np.zeros(n)
        )
        innovations[rows] = draws
        expected[rows] += location + scale * draws
    np.testing.assert_array_equal(result, expected)
    np.testing.assert_array_equal(original, np.linspace(-1, 1, 40))
    assert probs is None
    assert receipt["draws"]["components"] == selected
    assert receipt["draws"]["uniforms"] == uniforms.tolist()
    assert receipt["draws"]["innovations"] == innovations.tolist()
    assert receipt["draws"]["component_counts"] == [selected.count(i) for i in range(5)]
    assert receipt["events"] == 40
    assert snapshot_generator(rng) == snapshot_generator(oracle)
    assert p.target_noise_from_dict(json.loads(json.dumps(asdict(plan)))) == plan


def test_point_identity_zero_weight_components_and_resource_failures() -> None:
    plan = p.TargetMixtureNoisePlan((p.TargetNoiseComponent(1.0, 0.0, 0.0, "point"),))
    rng = np.random.default_rng(1)
    actual, _, record = p.draw_target_noise(
        plan, np.array([2.0, -3.0]), classes=0, probabilities=None, rng=rng
    )
    np.testing.assert_array_equal(actual, [2.0, -3.0])
    assert record["changed"] == 0
    oracle = np.random.default_rng(1)
    oracle.random(2)
    assert snapshot_generator(rng) == snapshot_generator(oracle)
    before = snapshot_generator(rng)
    with pytest.raises(ValueError, match="regression"):
        p.draw_target_noise(plan, np.array([0, 1]), classes=2, probabilities=None, rng=rng)
    with pytest.raises(p.GenerationResourceError, match="limits"):
        p.draw_target_noise(
            plan,
            np.zeros(2),
            classes=0,
            probabilities=None,
            rng=rng,
            limits=p.CausalLimits(parameters=1),
        )
    with pytest.raises(p.GenerationResourceError, match="limits"):
        p.draw_target_noise(
            plan,
            np.zeros(2),
            classes=0,
            probabilities=None,
            rng=rng,
            limits=p.CausalLimits(working_bytes=65536),
        )
    with pytest.raises(ValueError, match="nonfinite"):
        p.draw_target_noise(
            p.TargetMixtureNoisePlan((p.TargetNoiseComponent(1.0, 1e308, 0.0, "point"),)),
            np.array([1e308]),
            classes=0,
            probabilities=None,
            rng=rng,
        )
    assert snapshot_generator(rng) == before
    with pytest.raises(ValueError, match="summing"):
        p.TargetMixtureNoisePlan((p.TargetNoiseComponent(0.1),))
    with pytest.raises(ValueError, match="component"):
        p.TargetNoiseComponent(1.0, family="point")
    with pytest.raises(ValueError, match="fields"):
        p.target_noise_from_dict({**asdict(plan), "extra": 1})


def test_mixture_guarded_archive_normalization_and_resume(tmp_path: Path) -> None:
    observation = g.ObservationRequest(
        p.MissingnessPlan("mcar", (0,), probability=0.2),
        target_transform=p.SupportTargetTransformPlan(),
        target_noise=mixture(),
        imputations=(p.ImputationSpec(0, "mean"),),
    )
    request = g.RunRequest(
        p.LinearRecipe(rows=16, context_rows=8, features=2, signal_features=2, active_features=2),
        seed=31,
        count=1,
        group_size=1,
        max_seconds=60,
        max_bytes=8_000_000,
        observation=observation,
    )
    assert g.request_from_dict(json.loads(json.dumps(asdict(request)))) == request
    generated = g.run_guarded(request, tmp_path)
    assert generated.returncode == 0, generated.stderr
    task = next(g.load_group(next(tmp_path.rglob("data-*.zip"))))
    source = p.restore_observation_source(task)
    expected = p.generate_task(request.recipe, seed=31, task_id=0)
    torch.testing.assert_close(source.targets, expected.targets, rtol=0, atol=0)
    record = json.loads(task.recipe_json)
    assert observation.matches(record, p.CausalLimits())
    assert not replace(observation, target_noise=p.TargetNoisePlan("gaussian")).matches(
        record, p.CausalLimits()
    )
    altered = json.loads(task.recipe_json)
    altered["observation"]["target_noise"]["draws"]["components"][0] = 999
    with pytest.raises(ValueError, match="metadata or identity differs"):
        replace(task, recipe_json=json.dumps(altered))
    with pytest.raises(ValueError, match="observed targets"):
        replace(task, targets=task.targets + 1)
    resumed = g.run_guarded(request, tmp_path)
    assert resumed.summary is not None
    assert resumed.summary["generated"] == 0
