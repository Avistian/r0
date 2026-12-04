"""Paper feature gate, literal intervals, support isolation and retained replay."""

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from r0.modules import generation as g
from r0.modules import priors as p
from r0.modules.priors.lib.paper_categorization import apply_paper_categorization


def plan(profile: str = "m2", scope: str = "population"):
    return p.PaperCategorizationPlan(profile, (0, 1), (3, 5), (1.0, 1.0), (1.0, 1.0), scope, True)


def test_literal_boundaries_and_full_vocabulary_permutations():
    x = torch.arange(32, dtype=torch.float64).reshape(16, 2)
    observed, schema, fit = apply_paper_categorization(
        plan(), x, torch.arange(8), (), rng=np.random.default_rng(42), limits=p.CausalLimits()
    )
    assert fit["applied"]
    for c in fit["columns"]:
        column: int = c["column"]
        expected = [
            c["permutation"][sum(b < v for b in c["boundaries"])]
            for v in x[:, column].numpy().tolist()
        ]
        assert observed[:, column].numpy().tolist() == expected
        assert c["boundaries"] == x[c["sampled_rows"], column].numpy().tolist()
        assert len(schema[column].vocabulary) == c["cardinality"]
        assert sorted(c["permutation"]) == list(range(c["cardinality"]))


def test_exact_p1_gate_draw_and_no_reroll():
    x = torch.ones((16, 2), dtype=torch.float64)
    counts = 0
    for seed in range(20):
        _, schema, fit = apply_paper_categorization(
            plan("p1"),
            x,
            torch.arange(8),
            (),
            rng=np.random.default_rng(seed),
            limits=p.CausalLimits(),
        )
        expected = np.random.default_rng(seed).random() < 0.2
        assert fit["applied"] == expected
        assert fit["table_probability"] == 0.2
        counts += int(expected)
        if expected:
            assert all(len(s.vocabulary) >= 3 for s in schema)
    assert 0 < counts < 20


def test_context_fit_does_not_read_query_values():
    x = torch.arange(32, dtype=torch.float64).reshape(16, 2)
    altered = x.clone()
    altered[8:] += 1000
    fits: list[dict[str, Any]] = []
    for values in (x, altered):
        _, _, fit = apply_paper_categorization(
            plan(scope="context"),
            values,
            torch.arange(8),
            (),
            rng=np.random.default_rng(9),
            limits=p.CausalLimits(),
        )
        fits.append(fit)
    assert fits[0] == fits[1]


def test_public_saved_online_ordered_stage(tmp_path: Path):
    base = p.LinearRecipe(rows=16, features=2, signal_features=2, active_features=2, context_rows=8)
    sequence = p.ObservationSequence((p.PaperCategorizationObservationStage(plan()),))
    run = g.RunRequest(
        base,
        seed=3,
        count=2,
        group_size=2,
        max_seconds=120,
        max_bytes=16_000_000,
        observation=g.OrderedObservationRequest.from_sequence(sequence),
    )
    report = g.run_generation(run, tmp_path)
    assert (report.completed, report.failed) == (2, 0)
    with g.OnlineDatasetStream(run) as stream:
        for task in g.load_group(next(tmp_path.rglob("data-*.zip"))):
            online = next(stream)
            assert torch.equal(task.inputs, online.task.inputs)
            assert task.recipe_json == online.task.recipe_json
            p.validate_observation_sequence(task)
            p.explain_generation(task, [0])
            stream.acknowledge(online.task_id, used_for_training=False)
    assert g.run_generation(run, tmp_path).attempted == 0


def test_boundaries_drop_source_conditional_probabilities():
    source = p.generate_task(
        p.LinearRecipe(
            rows=16,
            features=2,
            signal_features=2,
            active_features=2,
            context_rows=8,
            task_type="binary",
            classes=2,
        ),
        seed=1,
        task_id=0,
    )
    observed = p.observe_sequence(
        source, p.ObservationSequence((p.PaperCategorizationObservationStage(plan()),)), seed=7
    )
    assert source.probabilities is not None
    assert observed.probabilities is None
    assert observed.observation_truth is not None
    assert json.loads(observed.observation_truth.record_json)["stages"]


def test_admission_precedes_rng():
    rng = np.random.default_rng(1)
    before = rng.bit_generator.state
    with pytest.raises(ValueError, match="resource"):
        apply_paper_categorization(
            plan(),
            torch.ones((16, 2)),
            torch.arange(8),
            (),
            rng=rng,
            limits=p.CausalLimits(parameters=1),
        )
    assert rng.bit_generator.state == before
    with pytest.raises(ValueError, match="M2"):
        replace(plan(), fraction=(0.2, 0.5))
