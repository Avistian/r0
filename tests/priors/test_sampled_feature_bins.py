"""Sampled feature buckets retain ties, fitting scope, and delivery identity."""

import json
from dataclasses import replace
from pathlib import Path

import torch

from r0.modules import priors as p


def test_constant_support_retains_empty_categories_and_saturates_tails():
    source = p.generate_task(
        p.LinearRecipe(rows=16, context_rows=8, features=1, signal_features=1, active_features=1),
        seed=3,
        task_id=4,
    )
    values = torch.full((16, 1), 2.0, dtype=torch.float64)
    values[source.query_indices[:3], 0] = torch.tensor([-100.0, 2.0, 100.0], dtype=torch.float64)
    source = replace(source, inputs=values)
    sequence = p.ObservationSequence(
        (
            p.SampledBinsObservationStage(
                p.SampledBinsPlan(columns=(0,), cardinalities=(3,)),
            ),
        )
    )
    task = p.observe_sequence(source, sequence, seed=7)
    assert [float(v) for v in task.inputs[source.query_indices[:3], 0]] == [0.0, 2.0, 2.0]
    assert [float(v) for v in task.inputs[source.context_indices, 0]] == [2.0] * 8
    assert task.feature_schema == (p.TrainingFeature("categorical", ("bin-0", "bin-1", "bin-2")),)
    assert torch.equal(task.targets, source.targets)
    assert task.observation_truth is not None
    fit = json.loads(task.observation_truth.record_json)["stages"][0]["fit"]
    assert fit["columns"][0]["edges"] == [2.0, 2.0, 2.0, 2.0]
    assert set(fit["columns"][0]["sampled_rows"]) <= set([int(v) for v in source.context_indices])
    p.validate_observation_sequence(task)


def test_context_fit_ignores_queries_and_population_scope_retains_actual_membership():
    source = p.generate_task(
        p.LinearRecipe(rows=16, context_rows=8, features=1, signal_features=1, active_features=1),
        seed=3,
        task_id=4,
    )
    source = replace(source, inputs=torch.arange(16, dtype=torch.float64).reshape(-1, 1))
    altered = source.inputs.clone()
    altered[source.query_indices] += 1000
    for scope in ("context", "population"):
        sequence = p.ObservationSequence(
            (
                p.SampledBinsObservationStage(
                    p.SampledBinsPlan(
                        (0,), (2, 4), fit_scope=scope, replacement=False, kind="ordinal"
                    ),
                ),
            )
        )
        task = p.observe_sequence(source, sequence, seed=7)
        changed = p.observe_sequence(replace(source, inputs=altered), sequence, seed=7)
        assert task.observation_truth is not None
        assert changed.observation_truth is not None
        fit = json.loads(task.observation_truth.record_json)["stages"][0]["fit"]
        changed_fit = json.loads(changed.observation_truth.record_json)["stages"][0]["fit"]
        item = fit["columns"][0]
        k = item["cardinality"]
        assert len(item["sampled_rows"]) == len(set(item["sampled_rows"])) == k + 1
        assert item["sampled_edges"] == [float(i) for i in item["sampled_rows"]]
        assert set(item["sampled_rows"]) <= set(fit["fit_rows"])
        # Scalar interval membership, independent of vectorized searchsorted.
        expected = [sum(v >= edge for edge in item["edges"][1:-1]) for v in range(16)]
        assert [float(v) for v in task.inputs[:, 0]] == expected
        if scope == "context":
            assert fit == changed_fit
            assert torch.equal(
                task.inputs[source.context_indices], changed.inputs[source.context_indices]
            )
        else:
            assert fit["fit_rows"] == list(range(16))
        p.validate_observation_sequence(task)


def test_sampled_bins_saved_online_resume_and_tamper(tmp_path: Path):
    import pytest

    from r0.modules import generation as g

    recipe = p.LinearRecipe(
        rows=16, context_rows=8, features=1, signal_features=1, active_features=1
    )
    sequence = p.ObservationSequence(
        (p.SampledBinsObservationStage(p.SampledBinsPlan((0,), (2, 3, 5))),)
    )
    request = g.RunRequest(
        recipe,
        seed=3,
        count=2,
        max_seconds=90,
        max_bytes=8_000_000,
        observation=g.OrderedObservationRequest.from_sequence(sequence, seed=7),
    )
    assert g.run_generation(request, tmp_path).completed == 2
    with g.OnlineDatasetStream(request, workers=1) as stream:
        for path in sorted(tmp_path.rglob("data-*.zip")):
            for saved in g.load_group(path):
                item = next(stream)
                assert torch.equal(saved.inputs, item.task.inputs)
                assert saved.recipe_json == item.task.recipe_json
                p.validate_observation_sequence(saved)
                assert saved.observation_truth is not None
                record = json.loads(saved.observation_truth.record_json)
                record["stages"][0]["fit"]["columns"][0]["edges"][0] += 1
                with pytest.raises(ValueError, match="receipts, order or identity"):
                    p.validate_observation_sequence(
                        replace(
                            saved,
                            observation_truth=replace(
                                saved.observation_truth, record_json=json.dumps(record)
                            ),
                        )
                    )
                stream.acknowledge(item.task_id, used_for_training=False)
        assert stream.state_dict()["trained"] == 0
    assert g.run_generation(request, tmp_path).attempted == 0


def test_impossible_without_replacement_catalog_is_refused_before_any_output():
    import pytest

    source = p.generate_task(
        p.LinearRecipe(rows=16, context_rows=8, features=1, signal_features=1, active_features=1),
        seed=3,
        task_id=4,
    )
    sequence = p.ObservationSequence(
        (
            p.SampledBinsObservationStage(
                p.SampledBinsPlan((0,), (2, 8), replacement=False),
            ),
        )
    )
    with pytest.raises(ValueError, match="enough fit rows"):
        p.observe_sequence(source, sequence, seed=7)


def test_lossy_bins_preserve_source_probabilities_only_in_truth():
    source = p.generate_task(
        p.LinearRecipe(
            rows=16,
            context_rows=8,
            features=1,
            signal_features=1,
            active_features=1,
            task_type="binary",
            classes=2,
        ),
        seed=3,
        task_id=4,
    )
    task = p.observe_sequence(
        source,
        p.ObservationSequence((p.SampledBinsObservationStage(p.SampledBinsPlan((0,), (1,))),)),
        seed=7,
    )
    assert task.probabilities is None
    assert source.probabilities is not None
    assert task.observation_truth is not None
    assert task.observation_truth.source_probabilities is not None
    assert torch.equal(task.observation_truth.source_probabilities, source.probabilities)
