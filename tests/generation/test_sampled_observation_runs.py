"""Per-task observation selection is bound to archives, identities and resume."""

import json
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pytest
import torch

from r0.modules import generation as g
from r0.modules import priors as p
from r0.modules.generation.lib.requests import generate_requested
from r0.modules.priors.lib.observation_identities import observation_identities
from r0.modules.priors.lib.representatives import encode


def request() -> g.RunRequest:
    observation = g.ObservationRequest(
        p.MissingnessPlan("mcar", (0,), probability=0.2),
        target_noise=p.TargetNoisePlan("gaussian", scale=0.1),
    )
    parameter = g.ObservationParameterPrior(
        "severity",
        (("plan", "probability"), ("target_noise", "scale")),
        p.NetworkScalarPrior("uniform", low=0.1, high=0.8),
    )
    prior = g.ObservationHyperprior(
        (g.ObservationRegime("mcar", json.dumps(asdict(observation)), (parameter,)),), (1.0,)
    )
    return g.RunRequest(
        p.LinearRecipe(rows=16, context_rows=8, features=1, signal_features=1, active_features=1),
        seed=7,
        count=2,
        group_size=1,
        max_seconds=30,
        max_bytes=8_000_000,
        sampling=g.RecipeSampling("polynomial"),
        observation=g.SampledObservationRequest(prior, selection_seed=91),
    )


def test_per_task_selection_archive_replay_and_source_restoration(tmp_path: Path) -> None:
    specification = request()
    first = generate_requested(specification, 0)
    second = generate_requested(specification, 1)
    a = json.loads(first.recipe_json)["observation"]
    b = json.loads(second.recipe_json)["observation"]
    assert a["version"] == "r0-missing-observation-v11"
    assert a["sampling"]["receipt"]["initial"] != b["sampling"]["receipt"]["initial"]
    assert a["plan"]["probability"] != b["plan"]["probability"]
    path = tmp_path / "tasks.zip"
    g.save_group(path, [(0, first), (1, second)], max_bytes=8_000_000)
    loaded = list(g.load_group(path))
    assert specification.observation is not None
    for index, task in enumerate(loaded):
        original = generate_requested(replace(specification, observation=None), index)
        restored = specification.observation.validate(task, p.CausalLimits())
        torch.testing.assert_close(restored.inputs, original.inputs, rtol=0, atol=0)
        torch.testing.assert_close(restored.targets, original.targets, rtol=0, atol=0)
        assert restored.recipe_json == original.recipe_json
        assert g.request_from_dict(asdict(specification)) == specification
    plan = g.CoveragePlan((g.CoverageStratum("sampled", replace(specification, count=1)),), 2)
    assert g.coverage_plan_from_json(plan.to_json()).to_json() == plan.to_json()


def test_guarded_resume_and_changed_prior_refused(tmp_path: Path) -> None:
    specification = request()
    result = g.run_guarded(specification, tmp_path)
    assert result.returncode == 0, result.stderr
    again = g.run_guarded(specification, tmp_path)
    assert again.returncode == 0, again.stderr
    assert again.summary is not None
    assert again.summary["generated"] == 0
    assert isinstance(specification.observation, g.SampledObservationRequest)
    changed = replace(
        specification, observation=replace(specification.observation, selection_seed=92)
    )
    rejected = g.run_guarded(changed, tmp_path)
    assert rejected.returncode != 0


def test_receipt_tampering_rejected_even_with_recomputed_outer_ids() -> None:
    task = generate_requested(request(), 0)
    assert task.observation_truth is not None
    for field in ("selection_seed", "receipt"):
        raw = json.loads(task.recipe_json)
        record = raw["observation"]
        if field == "selection_seed":
            record["sampling"][field] += 1
        else:
            record["sampling"]["receipt"]["selected_index"] = 17
        ids = observation_identities(record)
        with pytest.raises(ValueError, match="source identity|complete replay"):
            replace(
                task,
                recipe_json=encode(raw),
                source_task_id=ids[0],
                episode_id=ids[1],
                observation_truth=replace(task.observation_truth, record_json=encode(record)),
            )


def test_query_label_mutation_does_not_change_selection() -> None:
    specification = request()
    source = generate_requested(replace(specification, observation=None), 0)
    changed = replace(source, targets=source.targets + 1000)
    assert specification.observation is not None
    before = specification.observation.apply(source, p.CausalLimits())
    after = specification.observation.apply(changed, p.CausalLimits())
    assert (
        json.loads(before.recipe_json)["observation"]["sampling"]
        == json.loads(after.recipe_json)["observation"]["sampling"]
    )
    np.testing.assert_array_equal(before.inputs.numpy(), after.inputs.numpy())


@pytest.mark.parametrize(
    "name",
    [
        "count-observations",
        "marginal-observations",
        "support-moments",
        "exponential-noise",
        "imputation",
        "support-targets",
        "target-mixture",
        "query-shifts",
        "latent-confounding",
    ],
)
def test_existing_stage_compositions_keep_exact_outputs(name: str, tmp_path: Path) -> None:
    raw = json.loads(Path(f"configs/generation/{name}-cpu.json").read_text())
    fixed = g.request_from_dict(raw)
    prior = g.ObservationHyperprior(
        (g.ObservationRegime(name, json.dumps(raw["observation"]), ()),), (1.0,)
    )
    sampled = replace(fixed, observation=g.SampledObservationRequest(prior))
    original = generate_requested(fixed, fixed.start)
    observed = generate_requested(sampled, sampled.start)
    torch.testing.assert_close(observed.inputs, original.inputs, rtol=0, atol=0, equal_nan=True)
    torch.testing.assert_close(observed.targets, original.targets, rtol=0, atol=0, equal_nan=True)
    path = tmp_path / "stage.zip"
    g.save_group(path, [(sampled.start, observed)], max_bytes=16_000_000)
    loaded = next(g.load_group(path))
    assert sampled.observation is not None
    restored = sampled.observation.validate(loaded, sampled.causal_limits or p.CausalLimits())
    source = generate_requested(replace(fixed, observation=None), fixed.start)
    torch.testing.assert_close(restored.inputs, source.inputs, rtol=0, atol=0)
    assert restored.recipe_json == source.recipe_json
