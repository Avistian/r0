"""Literal Gamma-rate/covariance and public lifecycle checks for the raw PFN GP."""

import json
import math
from dataclasses import asdict, replace
from pathlib import Path
from typing import cast

import numpy as np
import pytest
import torch

from r0.modules import generation as g
from r0.modules import priors as p
from r0.modules.priors.lib.pfn_gp_hyperprior import pfn_gamma_draws


def recipe():
    return p.PFNGPHyperpriorRecipe(
        p.LinearRecipe(rows=16, features=2, signal_features=2, active_features=2, context_rows=8),
        p.InputDistribution(distribution="uniform"),
    )


def test_source_shape_rate_and_augmented_noise_identity():
    actual = pfn_gamma_draws(np.random.default_rng(42))
    oracle = np.random.default_rng(42)
    expected = (
        oracle.gamma(1.0001),
        oracle.random(),
        oracle.gamma(2, 1 / 0.15),
        oracle.gamma(3, 1 / 6),
    )
    assert actual == expected


def test_literal_matern_covariance_raw_scale_and_noise_units():
    task = p.generate_task(recipe(), seed=42, task_id=0)
    truth = json.loads(task.mechanism_json)
    h = truth["hyperparameters"]
    x = task.inputs.numpy()
    cov = np.empty((len(x), len(x)))
    for i in range(len(x)):
        for j in range(len(x)):
            r = (
                math.sqrt(sum((a - b) ** 2 for a, b in zip(x[i], x[j], strict=True)))
                / h["length_scale"]
            )
            v = math.sqrt(5) * r
            cov[i, j] = h["output_variance"] * (1 + v + v * v / 3) * math.exp(-v)
    np.testing.assert_allclose(truth["covariance"], cov, rtol=2e-14, atol=1e-14)
    assert np.diag(cov)[0] == h["output_variance"]
    noise = truth["noise_augmentation"]
    logvar = math.log(noise["gamma_draw"]) + math.log(noise["uniform"]) / 0.0001
    assert logvar == noise["log_variance"]
    assert truth["noise_standard_deviation"] == math.exp(logvar / 2)
    expected = task.scores[:, 0] + truth["noise_standard_deviation"] * torch.tensor(
        truth["noise_standard_normal"]
    )
    torch.testing.assert_close(task.targets, expected, rtol=0, atol=0)
    decoded = p.recipe_from_dict(json.loads(task.recipe_json)["recipe"])
    torch.testing.assert_close(
        p.generate_task(decoded, seed=42, task_id=0).targets, task.targets, rtol=0, atol=0
    )
    draws = truth["raw_hyperparameter_draws"]
    altered = replace(decoded, draws=(*draws[:2], draws[2] * 2, draws[3]))
    with pytest.raises(ValueError, match="keyed"):
        p.generate_task(altered, seed=42, task_id=0)


def test_split_does_not_change_source_population():
    first = p.generate_task(recipe(), seed=1, task_id=2)
    second = p.generate_task(
        replace(recipe(), task=replace(recipe().task, split=4, context_rows=10)), seed=1, task_id=2
    )
    assert torch.equal(first.inputs, second.inputs)
    assert torch.equal(first.targets, second.targets)
    assert first.source_task_id == second.source_task_id
    assert first.episode_id != second.episode_id


def test_saved_online_decode_resume(tmp_path: Path):
    run = g.RunRequest(
        recipe(), seed=7, count=2, group_size=2, max_seconds=120, max_bytes=16_000_000
    )
    assert g.request_from_dict(asdict(run)) == run
    result = g.run_generation(run, tmp_path)
    assert (result.completed, result.failed) == (2, 0)
    saved = list(g.load_group(next(tmp_path.rglob("data-*.zip"))))
    with g.OnlineDatasetStream(run) as stream:
        for task in saved:
            p.explain_generation(task, [0])
            item = next(stream)
            assert item.task.recipe_json == task.recipe_json
            assert torch.equal(item.task.targets, task.targets)
            stream.acknowledge(item.task_id, used_for_training=False)
    assert g.run_generation(run, tmp_path).attempted == 0


def test_inspection_and_underflow_are_explicit():
    task = p.generate_task(recipe(), seed=42, task_id=0)
    trace = p.explain_generation(task, [0, 3])
    assert trace["kind"] == "pfn_gp_gamma"
    assert trace["nodes"][-1]["values"] == task.targets[[0, 3], None].numpy().tolist()
    assert json.loads(task.mechanism_json)["noise_augmentation"]["std_underflow"]
    with pytest.raises(ValueError, match="semantic replay"):
        p.explain_generation(replace(task, scores=task.scores + 1), [0])


def test_noise_std_survives_variance_underflow():
    task = p.generate_task(recipe(), seed=5200100, task_id=11)
    truth = json.loads(task.mechanism_json)
    assert truth["noise_augmentation"]["variance_underflow"]
    assert not truth["noise_augmentation"]["std_underflow"]
    assert truth["noise_standard_deviation"] > 0


@pytest.mark.parametrize("task_id", [1, 7, 8, 9])
def test_nonzero_noise_mapping_from_retained_predeclared_ids(task_id: int):
    task = p.generate_task(recipe(), seed=5200100, task_id=task_id)
    truth = json.loads(task.mechanism_json)
    noise = truth["noise_augmentation"]
    assert not noise["variance_underflow"]
    std = math.exp((math.log(noise["gamma_draw"]) + math.log(noise["uniform"]) / 0.0001) / 2)
    expected = task.scores[:, 0] + std * torch.tensor(
        truth["noise_standard_normal"], dtype=torch.float64
    )
    torch.testing.assert_close(task.targets, expected, rtol=0, atol=0)


def test_admission_and_source_scope_refuse_before_draw():
    with pytest.raises(ValueError, match="operational"):
        replace(recipe(), limits=p.CausalLimits(parameters=1))
    with pytest.raises(ValueError, match="regression"):
        replace(recipe(), task=replace(recipe().task, task_type="binary", classes=2))
    with pytest.raises(ValueError, match="adapter noise"):
        replace(recipe(), task=replace(recipe().task, noise_ratio=0.1))


def test_joint_gp_is_not_admitted_as_independent_analytic_component():
    with pytest.raises(ValueError, match="analytic"):
        p.FunctionComponent(recipe())


def test_disclosed_fixed_rbf_covariance_and_diagonal_noise():
    fixed = replace(recipe(), prior="fixed-rbf")
    task = p.generate_task(fixed, seed=8, task_id=0)
    card = json.loads(task.mechanism_json)
    assert card["noise_augmentation"] is None
    assert card["raw_hyperparameter_draws"] == []
    x = cast(list[list[float]], task.inputs.numpy().tolist())
    cov = [
        [math.exp(-sum((a - b) ** 2 for a, b in zip(u, v, strict=True)) / (2 * 0.6**2)) for v in x]
        for u in x
    ]
    np.testing.assert_allclose(card["covariance"], cov, rtol=2e-14, atol=1e-14)
    assert card["hyperparameters"]["noise_variance"] == 1e-4
    assert card["noise_standard_deviation"] == 0.01
    expected = task.scores[:, 0] + 0.01 * torch.tensor(
        card["noise_standard_normal"], dtype=torch.float64
    )
    assert torch.equal(task.targets, expected)
    assert p.explain_generation(task, [0])["prior"] == "fixed-rbf"
    assert p.recipe_from_dict(asdict(fixed)) == fixed


def test_inspection_rejects_forged_target_metadata():
    task = p.generate_task(recipe(), seed=42, task_id=0)
    changed = (
        replace(task, task_type="binary"),
        replace(task, classes=("forged",)),
        replace(task, probabilities=torch.ones((16, 1), dtype=torch.float64)),
    )
    for forged in changed:
        with pytest.raises(ValueError, match="semantic replay"):
            p.explain_generation(forged, [0])
