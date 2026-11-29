"""Joint observation cells retain source identity, measured policies and old campaigns."""

import json
from dataclasses import replace
from functools import cache
from pathlib import Path
from typing import Any

import pytest
import torch

from r0.modules import generation as g
from r0.modules import priors as p
from r0.modules.generation.lib.campaign_observation import observation_campaign_strata
from r0.modules.generation.lib.requests import generate_requested


@cache
def cells() -> tuple[g.CoverageStratum, ...]:
    return observation_campaign_strata(seed=30, minimum=2, limits=None, version="test")


def test_v10_grid_preserves_old_requests_and_bounds_100m_plan():
    previous = g.generator_campaign(
        version="generator-campaign-candidate-v9", total=2752, minimum_per_stratum=2
    )
    plan = g.generator_campaign(
        version="generator-campaign-candidate-v10", total=2864, minimum_per_stratum=2
    )
    assert len(plan.strata) == 1432
    assert [s.request for s in plan.strata[:1376]] == [s.request for s in previous.strata]
    assert len(plan.to_json().encode()) < 8 * 1024**2
    assert g.coverage_plan_from_json(plan.to_json()).to_json() == plan.to_json()
    large = replace(
        plan, total=100_000_000, strata=tuple(replace(s, minimum=1000) for s in plan.strata)
    )
    allocated = g.coverage_allocations(large)
    assert sum(a.count for a in allocated) == 100_000_000
    assert min(a.count for a in allocated) >= 1000
    assert {dict(s.tags)["family"] for s in cells()} == {
        "polynomial",
        "dense",
        "forest-support-only",
        "forest-batch-refit-reference",
        "forest-mixed-independent",
    }
    assert sum(dict(s.tags)["missingness"] == "mnar-latent" for s in cells()) == 6


@pytest.mark.parametrize("cell", cells(), ids=lambda c: c.key)
def test_every_joint_cell_restores_exact_source_and_policy_receipt(cell: g.CoverageStratum):
    request = cell.request
    assert isinstance(request.observation, g.SampledObservationRequest)
    receipts: list[dict[str, Any]] = []
    mechanisms: list[dict[str, Any]] = []
    for task_id in (0, 1):
        task = generate_requested(request, task_id)
        clean = generate_requested(replace(request, observation=None), task_id)
        restored = request.observation.validate(task, p.CausalLimits())
        torch.testing.assert_close(restored.inputs, clean.inputs, rtol=0, atol=0)
        torch.testing.assert_close(restored.targets, clean.targets, rtol=0, atol=0)
        assert restored.recipe_json == clean.recipe_json
        record = json.loads(task.recipe_json)
        receipt = record["observation"]["sampling"]["receipt"]
        mode = receipt["prior"]["regimes"][receipt["selected_index"]]["key"]
        assert mode in {r.key for r in request.observation.prior.regimes}
        realized = json.loads(receipt["realized_json"])
        path = (
            "coefficients"
            if mode == "mar"
            else "slope"
            if mode in ("mnar-self", "mnar-latent")
            else "probability"
        )
        severity = realized["plan"][path][0] if mode == "mar" else realized["plan"][path]
        assert severity == realized["target_noise"]["scale"]
        assert task.inputs.shape == clean.inputs.shape
        if mode == "mnar-latent":
            assert realized["simulator_driver"]["channel"] == task.inputs.shape[1]
            recipe = record["recipe"]
            assert len(recipe["nodes"][0]["function"]["matrix"]) == task.inputs.shape[1] + 1
            assert all(c != task.inputs.shape[1] for _, c in recipe["observed"])
        receipts.append(receipt)
        mechanisms.append(record["recipe"])
    assert receipts[0] != receipts[1]
    assert mechanisms[0] != mechanisms[1]


@pytest.mark.parametrize(
    "family",
    [
        "polynomial",
        "dense",
        "forest-support-only",
        "forest-batch-refit-reference",
        "forest-mixed-independent",
    ],
)
def test_guarded_joint_cells_archive_and_resume(family: str, tmp_path: Path):
    mode = "mnar-latent" if family.startswith("forest-") else "sampled-mix"
    cell = next(c for c in cells() if c.key == f"observation-policy.{family}.small-{mode}")
    plan = g.CoveragePlan((cell,), total=2, shard_size=2)
    first = g.run_coverage_shard(plan, 0, tmp_path)
    assert first.returncode == 0, first.stderr
    records = [t for archive in tmp_path.rglob("data-*.zip") for t in g.load_group(archive)]
    assert len(records) == 2
    assert isinstance(cell.request.observation, g.SampledObservationRequest)
    for task in records:
        cell.request.observation.validate(task, p.CausalLimits())
    again = g.run_coverage_shard(plan, 0, tmp_path)
    assert again.returncode == 0, again.stderr
    assert again.summary is not None
    assert again.summary["generated"] == 0


@pytest.mark.parametrize(
    "population", ["support-only", "batch-refit-reference", "mixed-independent"]
)
@pytest.mark.parametrize("sampled", [False, True])
def test_driver_replay_of_fixed_and_sampled_population_never_refits(
    population: str, sampled: bool, monkeypatch: pytest.MonkeyPatch
):
    cell = next(
        c for c in cells() if c.key == f"observation-policy.forest-{population}.small-mnar-latent"
    )
    request = cell.request
    assert request.construction is not None
    assert isinstance(request.observation, g.SampledObservationRequest)
    if not sampled:
        controls = json.loads(request.construction.controls_json)
        controls["topology"] = "population-fitted"
        controls["fits"] = [{"node": 1, "plan": controls["fits"][0]["prior"]["base"]}]
        request = replace(
            request,
            construction=g.GraphConstruction(json.dumps(controls), request.construction.seed),
        )
    policy = request.observation
    assert isinstance(policy, g.SampledObservationRequest)
    clean = generate_requested(replace(request, observation=None), 9)

    def fail(*args: Any, **kwargs: Any):
        raise AssertionError("driver replay must not refit")

    monkeypatch.setattr("r0.modules.priors.lib.fitted_population_fit.fit_backend", fail)
    observed = policy.apply(clean, p.CausalLimits())
    restored = policy.validate(observed, p.CausalLimits())
    assert restored.source_task_id == clean.source_task_id
    torch.testing.assert_close(restored.inputs, clean.inputs, rtol=0, atol=0)
    torch.testing.assert_close(restored.targets, clean.targets, rtol=0, atol=0)
