"""Independent integer allocation, source gates and native categorical transport."""

from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from r0.modules import generation as g
from r0.modules import priors as p
from r0.modules.priors.lib.kumo_high_cardinality import apply_kumo_high_cardinality
from r0.modules.priors.lib.observation_sequence_evaluation import observation_stage_rng


def plan(**kwargs: Any):
    return replace(
        p.KumoHighCardinalityPlan(
            2,
            (1,),
            (201,),
            1.0,
            "population",
            "value-then-original-row-index",
            "one-per-category-plus-largest-remainder-power-law",
        ),
        **kwargs,
    )


def apply(x: torch.Tensor, **kwargs: Any):
    return apply_kumo_high_cardinality(
        plan(**kwargs),
        x,
        torch.arange(220),
        (),
        rng=np.random.default_rng(34),
        limits=p.CausalLimits(),
    )


def test_exact_scalar_power_counts_and_more_than_200_observed_categories():
    x = torch.arange(256, dtype=torch.float64)[:, None]
    actual, schema, receipt = apply(x)
    weights = [1 / rank for rank in range(1, 202)]
    shares = [55 * weight / sum(weights) for weight in weights]
    extra = [int(value) for value in shares]
    for i in sorted(range(201), key=lambda i: (-(shares[i] - extra[i]), i))[: 55 - sum(extra)]:
        extra[i] += 1
    expected = [i for i, count in enumerate(extra) for _ in range(count + 1)]
    assert actual[:, 0].numpy().tolist() == expected
    assert len(set(expected)) == len(schema[0].vocabulary) == 201
    assert receipt["columns"][0]["fit_counts"] == [v + 1 for v in extra]
    assert schema[0].kind == "categorical"


def test_context_fit_and_tie_policy_are_explicit():
    x = torch.zeros((256, 1), dtype=torch.float64)
    actual, _, receipt = apply(x, fit_scope="context")
    assert receipt["columns"][0]["observed_categories"] == 201
    changed = x.clone()
    changed[220:] = 999
    alternate, _, second = apply(changed, fit_scope="context")
    assert torch.equal(actual[:220], alternate[:220])
    assert receipt == second
    assert receipt["columns"][0]["edge_values"] == [0.0] * 200
    assert receipt["columns"][0]["ties"] == "value-then-original-row-index"


def test_infeasible_authored_cardinality_is_retained_without_fallback():
    _, schema, receipt = apply(torch.zeros((256, 1), dtype=torch.float64), category_counts=(300,))
    assert not receipt["applied"]
    assert schema[0].kind == "continuous"
    assert receipt["columns"][0]["status"] == "insufficient-fit-rows"
    _, _, too_many = apply(torch.zeros((256, 1), dtype=torch.float64), column_counts=(3,))
    assert too_many["status"] == "insufficient-eligible-columns"


def test_stage_row_and_exact_five_percent_gates():
    x = torch.zeros((256, 1), dtype=torch.float64)
    for stage, rows, status in [(1, 256, "stage-disabled"), (2, 200, "fewer-than-201-rows")]:
        rng = np.random.default_rng(34)
        before = rng.bit_generator.state
        _, _, receipt = apply_kumo_high_cardinality(
            plan(stage=stage), x[:rows], torch.arange(100), (), rng=rng, limits=p.CausalLimits()
        )
        assert receipt["status"] == status
        assert before == rng.bit_generator.state
    for seed in range(40):
        _, _, receipt = apply_kumo_high_cardinality(
            plan(),
            x,
            torch.arange(220),
            (),
            rng=np.random.default_rng(seed),
            limits=p.CausalLimits(),
        )
        assert receipt["applied"] == (np.random.default_rng(seed).random() < 0.05)


def test_public_decoder_archive_online_and_posterior_custody(tmp_path: Path):
    recipe = p.LinearRecipe(
        rows=256,
        context_rows=220,
        features=1,
        signal_features=1,
        active_features=1,
        task_type="binary",
        classes=2,
    )
    source = p.generate_task(recipe, seed=30, task_id=7)
    seed = next(i for i in range(1000) if observation_stage_rng(i, 30, 7, 0).random() < 0.05)
    sequence = p.ObservationSequence((p.KumoHighCardinalityObservationStage(plan()),))
    decoded = p.observation_sequence_from_dict(p.observation_sequence_record(sequence))
    actual = p.observe_sequence(source, decoded, seed=seed)
    assert actual.probabilities is None
    assert actual.observation_truth is not None
    assert actual.observation_truth.source_probabilities is not None
    assert source.probabilities is not None
    assert torch.equal(actual.observation_truth.source_probabilities, source.probabilities)
    assert len(np.unique(actual.inputs[:, 0].numpy())) == 201
    p.validate_observation_sequence(actual)
    path = tmp_path / "coded.zip"
    g.save_group(path, [(7, actual)], max_bytes=8_000_000)
    loaded = next(g.load_group(path))
    assert loaded.feature_schema == actual.feature_schema
    assert torch.equal(loaded.inputs, actual.inputs)
    request = g.RunRequest(
        recipe,
        seed=30,
        start=7,
        count=1,
        max_seconds=30,
        max_bytes=8_000_000,
        group_size=1,
        observation=g.OrderedObservationRequest.from_sequence(sequence, seed=seed),
    )
    with g.OnlineDatasetStream(request, workers=1) as stream:
        item = next(stream)
        assert item.task.feature_schema == actual.feature_schema
        assert torch.equal(item.task.inputs, actual.inputs)
        stream.acknowledge(item.task_id)


@pytest.mark.parametrize(
    "change",
    [{"category_counts": (200,)}, {"column_counts": (4,)}, {"exponent": 0}, {"ties": "implicit"}],
)
def test_invalid_controls_refuse(change: dict[str, Any]):
    with pytest.raises(ValueError, match="explicit bounded authored laws"):
        plan(**change)
