"""Finite source gates, independent scalar bins, context isolation and transport."""

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from r0.modules import generation as g
from r0.modules import priors as p
from r0.modules.priors.lib.causal_limits import CausalLimits
from r0.modules.priors.lib.kumo_coarsening import apply_kumo_coarsening
from r0.modules.priors.lib.observation_sequence_evaluation import observation_stage_rng


def plan(**kwargs: Any):
    return replace(
        p.KumoCoarseningPlan(
            2, (1.0, 1.0), (4,), 1.0, "context", "support-span-nearest-even-clipped"
        ),
        **kwargs,
    )


def apply(value: torch.Tensor, selected: tuple[p.TrainingFeature, ...] = (), **kwargs: Any):
    return apply_kumo_coarsening(
        plan(**kwargs),
        value,
        torch.arange(8),
        selected or (),
        rng=np.random.default_rng(3),
        limits=CausalLimits(),
    )


def test_equal_frequency_independent_edges_and_query_isolation():
    x = torch.arange(16, dtype=torch.float64)[:, None]
    actual, receipt = apply(x)
    expected = [sum(v >= edge for edge in (1.75, 3.5, 5.25)) for v in range(16)]
    assert actual[:, 0].numpy().tolist() == expected
    assert receipt["columns"][0]["edges"] == [1.75, 3.5, 5.25]
    changed = x.clone()
    changed[8:] = -100
    alternative, second = apply(changed)
    assert torch.equal(actual[:8], alternative[:8])
    assert receipt == second


def test_fixed_step_scalar_rounding_and_constant_qualification():
    x = torch.arange(16, dtype=torch.float64)[:, None]
    actual, receipt = apply(x, equal_frequency_probability=0.0)
    expected = [round(min(v, 7) / 7 * 3) / 3 * 7 for v in range(16)]
    np.testing.assert_allclose(actual[:, 0], expected, atol=1e-14)
    assert receipt["columns"][0]["observed_levels"] == 4
    _, constant = apply(torch.ones_like(x))
    assert constant["columns"][0]["observed_levels"] == 1
    assert constant["columns"][0]["requested_levels"] == 4


def test_stage_gate_no_rng_consumption_and_exact_table_gate():
    x = torch.arange(16, dtype=torch.float64)[:, None]
    rng = np.random.default_rng(3)
    before = rng.bit_generator.state
    _, disabled = apply_kumo_coarsening(
        plan(stage=1), x, torch.arange(8), (), rng=rng, limits=CausalLimits()
    )
    assert before == rng.bit_generator.state
    assert disabled["status"] == "stage-disabled"
    for seed in range(40):
        _, receipt = apply_kumo_coarsening(
            plan(), x, torch.arange(8), (), rng=np.random.default_rng(seed), limits=CausalLimits()
        )
        assert receipt["applied"] == (np.random.default_rng(seed).random() < 0.1)


def test_schema_eligibility_and_extreme_finite_inputs():
    x = torch.arange(16, dtype=torch.float64)[:, None]
    _, receipt = apply(x, (p.TrainingFeature("count"),))
    assert receipt["status"] == "no-continuous-columns"
    extreme = torch.tensor([-1e308, 1e308] * 8, dtype=torch.float64)[:, None]
    for probability in (0.0, 1.0):
        output, fit = apply(extreme, equal_frequency_probability=probability)
        assert torch.isfinite(output).all()
        assert fit["columns"][0]["observed_levels"] <= 4


def test_public_decode_archive_online_and_source_probability_custody(tmp_path: Path):
    recipe = p.LinearRecipe(
        rows=16,
        context_rows=8,
        features=2,
        signal_features=2,
        active_features=2,
        task_type="binary",
        classes=2,
    )
    source = p.generate_task(recipe, seed=30, task_id=7)
    seed = next(i for i in range(100) if observation_stage_rng(i, 30, 7, 0).random() < 0.1)
    sequence = p.ObservationSequence((p.KumoCoarseningObservationStage(plan()),))
    decoded = p.observation_sequence_from_dict(p.observation_sequence_record(sequence))
    observed = p.observe_sequence(source, decoded, seed=seed)
    assert observed.probabilities is None
    assert observed.observation_truth is not None
    assert observed.observation_truth.source_probabilities is not None
    assert source.probabilities is not None
    assert torch.equal(observed.observation_truth.source_probabilities, source.probabilities)
    p.validate_observation_sequence(observed)
    archive = tmp_path / "task.zip"
    g.save_group(archive, [(7, observed)], max_bytes=8_000_000)
    loaded = next(g.load_group(archive))
    assert torch.equal(loaded.inputs, observed.inputs)
    request = g.RunRequest(
        recipe,
        seed=30,
        count=1,
        start=7,
        max_seconds=30,
        max_bytes=8_000_000,
        group_size=1,
        observation=g.OrderedObservationRequest.from_sequence(sequence, seed=seed),
    )
    with g.OnlineDatasetStream(request, workers=1) as stream:
        item = next(stream)
        assert torch.equal(item.task.inputs, observed.inputs)
        stream.acknowledge(item.task_id)
    raw = json.loads(observed.observation_truth.record_json)
    assert raw["stages"][0]["fit"]["applied"]


@pytest.mark.parametrize(
    "change",
    [{"stage": True}, {"levels": (1,)}, {"fraction_bounds": (0.0, 1.0)}, {"fit_scope": "query"}],
)
def test_invalid_controls_refuse(change: dict[str, Any]):
    with pytest.raises(ValueError, match="explicit bounded authored laws"):
        plan(**change)
