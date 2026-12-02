"""Literal empirical targets, semantic domain refusal and archive/online custody."""

import json
from dataclasses import asdict, replace
from pathlib import Path

import pytest
import torch

from r0.modules import generation as g
from r0.modules import priors as p


def test_scalar_midrank_interpolation_ties_tails_and_query_invariant_fit() -> None:
    plan = p.SupportQuantileTargetPlan("continuous", "authored-continuous-score")
    targets = torch.tensor([1.0, 1.0, 5.0, 9.0, 3.0, -8.0, 20.0], dtype=torch.float64)
    context = torch.tensor([0, 1, 2, 3])
    output, receipt = p.apply_support_quantile_target(
        plan, targets, context, task_type="regression"
    )
    # Four context ranks: tied ones occupy ranks1/2, five rank3, nine rank4.
    expected = torch.tensor([0.25, 0.25, 0.625, 0.875, 0.4375, 0.0, 1.0], dtype=torch.float64)
    assert torch.equal(output, expected)
    changed = targets.clone()
    changed[4:] = torch.tensor([100.0, 80.0, -100.0])
    _, again = p.apply_support_quantile_target(plan, changed, context, task_type="regression")
    assert receipt == again
    assert p.target_transform_from_dict(json.loads(json.dumps(asdict(plan)))) == plan
    assert torch.all(output[targets.argsort()].diff() >= 0)


@pytest.mark.parametrize("domain", ["discrete", "unknown"])
def test_domain_refusal_precedes_values_and_never_uses_float_dtype_as_proof(domain: str) -> None:
    plan = p.SupportQuantileTargetPlan(domain, "declared-source-domain")
    with pytest.raises(ValueError, match="continuous origin"):
        p.apply_support_quantile_target(
            plan,
            torch.tensor([0.0, 1.0], dtype=torch.float64),
            torch.tensor([0]),
            task_type="regression",
        )


def test_constant_context_and_invalid_indices() -> None:
    plan = p.SupportQuantileTargetPlan("continuous", "constant-real-valued-source")
    values = torch.tensor([2.0, 2.0, 1.0, 3.0], dtype=torch.float64)
    output, _ = p.apply_support_quantile_target(
        plan, values, torch.tensor([0, 1]), task_type="regression"
    )
    assert torch.equal(output, torch.tensor([0.5, 0.5, 0.0, 1.0], dtype=torch.float64))
    for indices in (torch.tensor([0, 0]), torch.tensor([-1]), torch.tensor([4])):
        with pytest.raises(ValueError, match="indices"):
            p.apply_support_quantile_target(plan, values, indices, task_type="regression")
    with pytest.raises(ValueError, match="continuous origin"):
        p.apply_support_quantile_target(plan, values, torch.tensor([0]), task_type="binary")


@pytest.mark.parametrize("sequence", [False, True])
def test_public_generation_archive_resume_online_and_original_target_custody(
    tmp_path: Path, sequence: bool
) -> None:
    plan = p.SupportQuantileTargetPlan("continuous", "linear-generator-score", "source units")
    observation = (
        g.OrderedObservationRequest.from_sequence(
            p.ObservationSequence((p.TargetTransformObservationStage(plan),))
        )
        if sequence
        else g.ObservationRequest(
            p.MissingnessPlan("mcar", (0,), probability=0), target_transform=plan
        )
    )
    request = g.RunRequest(
        p.LinearRecipe(rows=32, context_rows=16, features=2, signal_features=2, active_features=2),
        seed=31,
        count=1,
        group_size=1,
        max_seconds=60,
        max_bytes=8_000_000,
        observation=observation,
    )
    assert g.request_from_dict(json.loads(json.dumps(asdict(request)))) == request
    result = g.run_generation(request, tmp_path)
    assert result.completed == 1
    assert g.run_generation(request, tmp_path).attempted == 0
    stored = next(g.load_group(next(tmp_path.rglob("data-*.zip"))))
    with g.OnlineDatasetStream(request) as stream:
        item = next(stream)
        assert torch.equal(item.task.targets, stored.targets)
        stream.acknowledge(item.task_id, used_for_training=False)
    original = p.restore_observation_source(stored)
    expected = p.generate_task(request.recipe, seed=31, task_id=0)
    assert torch.equal(original.targets, expected.targets)
    assert stored.probabilities is None
    assert stored.observation_truth is not None
    assert stored.target_origin == "observed-target-v1"
    assert not torch.equal(stored.targets, original.targets)
    changed = replace(plan, declaration="different-source-domain-proof")
    assert changed != plan
