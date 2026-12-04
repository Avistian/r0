"""Independent posthoc equations, rank-boundary behavior and observation custody."""

import copy
import json
import math
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from r0.modules import generation as g
from r0.modules import priors as p


def source(*, classes: int = 0, rows: int = 16):
    return p.generate_task(
        p.LinearRecipe(
            rows=rows,
            context_rows=rows // 2,
            features=2,
            signal_features=2,
            active_features=2,
            task_type="regression" if not classes else "multiclass",
            classes=classes,
        ),
        seed=30,
        task_id=7,
    )


def fit(task: p.TrainingTask):
    assert task.observation_truth is not None
    return next(
        s["fit"]
        for s in json.loads(task.observation_truth.record_json)["stages"]
        if s["kind"] == "kumo-relabel"
    )


def raw(record: dict[str, Any], role: str):
    item = next(d for d in record["raw"] if d["role"] == role)
    return np.asarray(item["values"]).reshape(item["shape"])


@pytest.mark.parametrize("family", ["linear", "mlp", "gp"])
def test_independent_equations_use_current_transformed_features(family: str):
    base = source()
    weights = (float(family == "linear"), float(family == "mlp"), float(family == "gp"))
    plan = p.KumoRelabelPlan(probability=1, family_weights=weights, gp_nugget=0.2)
    sequence = p.ObservationSequence(
        (
            p.MeasurementObservationStage(
                (p.MeasurementStage("affine", (0,), (("scale", 2.0), ("shift", 1.0))),)
            ),
            p.KumoRelabelObservationStage(plan),
        )
    )
    task = p.observe_sequence(base, sequence, seed=42)
    record = fit(task)
    assert record["family"] == family
    x = base.inputs.numpy().copy()
    x[:, 0] = 2 * x[:, 0] + 1
    x = x[:, record["columns"]]
    width = x.shape[1]
    if family == "linear":
        expected = x @ (raw(record, "weights") / math.sqrt(width)) + float(raw(record, "bias"))
    elif family == "mlp":
        a = raw(record, "hidden-weights") / math.sqrt(width)
        b = raw(record, "hidden-bias")
        c = raw(record, "output-weights") / math.sqrt(plan.hidden_width)
        expected = np.asarray(
            [
                sum(
                    math.tanh(sum(float(v * w) for v, w in zip(row, a[:, j], strict=True)) + b[j])
                    * c[j]
                    for j in range(plan.hidden_width)
                )
                + float(raw(record, "output-bias"))
                for row in x
            ]
        )
    else:
        diagonal = plan.gp_amplitude**2 + plan.gp_nugget
        covariance = plan.gp_amplitude**2 * math.exp(
            -sum(float(v * v) for v in x[0] - x[1]) / 2 / plan.gp_length_scale**2
        )
        z = raw(record, "standard-normal")
        expected = np.asarray(
            [
                math.sqrt(diagonal) * z[0],
                covariance / math.sqrt(diagonal) * z[0]
                + math.sqrt(diagonal - covariance**2 / diagonal) * z[1],
            ]
        )
    np.testing.assert_allclose(
        task.targets.numpy()[: len(expected)], expected, rtol=1e-13, atol=1e-13
    )
    assert torch.equal(
        task.inputs,
        torch.tensor(
            np.column_stack((2 * base.inputs[:, 0].numpy() + 1, base.inputs[:, 1].numpy()))
        ),
    )
    p.validate_observation_sequence(task)
    inspected = p.explain_generation(task, [15, 0, 15])
    assert inspected["rows"] == [15, 0, 15]


def test_random_classes_rank_jitter_only_crosses_nearby_boundaries():
    base = source(classes=3)
    plan = p.KumoRelabelPlan(probability=1, family_weights=(1.0, 0.0, 0.0), rank_jitter=0.15)
    task = p.observe_sequence(
        base, p.ObservationSequence((p.KumoRelabelObservationStage(plan),)), seed=42
    )
    record = fit(task)
    ranks = np.asarray(record["ranks"])
    jitter = np.asarray(record["jitter"])
    cuts = np.asarray(record["frequency_fit"]["thresholds"])
    expected = np.searchsorted(cuts, ranks + jitter, side="right")
    np.testing.assert_array_equal(task.targets.numpy(), expected)
    clean = np.searchsorted(cuts, ranks, side="right")
    changed = expected != clean
    assert changed.any()
    assert np.all(np.min(abs(ranks[changed, None] - cuts), axis=1) <= plan.rank_jitter)
    assert task.probabilities is None
    assert task.observation_truth is not None
    assert task.observation_truth.source_probabilities is not None
    assert base.probabilities is not None
    assert torch.equal(task.observation_truth.source_probabilities, base.probabilities)
    assert task.classes == base.classes
    p.validate_observation_sequence(task)


def test_score_ties_remain_tied_without_rank_noise():
    base = source(classes=3)
    plan = p.KumoRelabelPlan(
        probability=1, family_weights=(1.0, 0.0, 0.0), weight_scale=0, bias_scale=0
    )
    task = p.observe_sequence(
        base, p.ObservationSequence((p.KumoRelabelObservationStage(plan),)), seed=42
    )
    assert bool(torch.all(task.targets == task.targets[0]))
    assert fit(task)["ranks"] == [0.5] * len(task.targets)
    # Missing classes are retained, never repaired by row-index label assignment.
    assert task.classes == base.classes


@pytest.mark.parametrize(
    "plan", [p.KumoRelabelPlan(probability=0), p.KumoRelabelPlan(probability=1, training_stage=1)]
)
def test_gate_and_stage_preserve_original_targets(plan: p.KumoRelabelPlan):
    base = source(classes=3)
    task = p.observe_sequence(
        base, p.ObservationSequence((p.KumoRelabelObservationStage(plan),)), seed=42
    )
    assert not fit(task)["active"]
    assert torch.equal(task.targets, base.targets)
    assert task.probabilities is not None
    assert base.probabilities is not None
    assert torch.equal(task.probabilities, base.probabilities)


def test_target_dependent_mask_uses_recomputed_labels():
    base = source(classes=3)
    plan = p.KumoRelabelPlan(probability=1, family_weights=(1.0, 0.0, 0.0))
    mask = p.MaskObservationStage(
        p.MissingnessPlan("mnar-target", (0,), probability=None, intercept=0.0, slope=1.0)
    )
    task = p.observe_sequence(
        base, p.ObservationSequence((p.KumoRelabelObservationStage(plan), mask)), seed=42
    )
    assert task.observation_truth is not None
    assert task.observation_truth.driver is not None
    assert torch.equal(task.observation_truth.driver, task.targets.to(torch.float64))
    p.validate_observation_sequence(task)


def test_refuses_gp_budget_nonfinite_and_tampered_receipt():
    from r0.modules.priors.lib.kumo_relabel_evaluation import recompute_kumo_targets

    base = source()
    rng = np.random.default_rng(42)
    before = copy.deepcopy(rng.bit_generator.state)
    with pytest.raises(ValueError, match="workspace"):
        recompute_kumo_targets(
            p.KumoRelabelPlan(probability=1, family_weights=(0.0, 0.0, 1.0), max_gp_rows=2),
            base.inputs,
            base.targets,
            None,
            classes=0,
            rng=rng,
            limits=p.CausalLimits(),
        )
    assert rng.bit_generator.state == before
    with pytest.raises(ValueError, match="finite"):
        recompute_kumo_targets(
            p.KumoRelabelPlan(),
            base.inputs * float("inf"),
            base.targets,
            None,
            classes=0,
            rng=rng,
            limits=p.CausalLimits(),
        )
    task = p.observe_sequence(
        base,
        p.ObservationSequence(
            (
                p.KumoRelabelObservationStage(
                    p.KumoRelabelPlan(probability=1, family_weights=(1.0, 0.0, 0.0))
                ),
            )
        ),
        seed=42,
    )
    assert task.observation_truth is not None
    record = json.loads(task.observation_truth.record_json)
    record["stages"][0]["fit"]["scores"][0] += 1
    with pytest.raises(ValueError, match="differ"):
        replace(
            task, observation_truth=replace(task.observation_truth, record_json=json.dumps(record))
        )


def test_saved_online_observation_and_resume(tmp_path: Path):
    plan = p.KumoRelabelPlan(probability=1, family_weights=(0.0, 1.0, 0.0))
    sequence = p.ObservationSequence((p.KumoRelabelObservationStage(plan),))
    request = g.RunRequest(
        p.LinearRecipe(
            rows=16,
            context_rows=8,
            features=2,
            signal_features=2,
            active_features=2,
            task_type="multiclass",
            classes=3,
        ),
        seed=30,
        count=1,
        max_seconds=60,
        max_bytes=32_000_000,
        observation=g.OrderedObservationRequest.from_sequence(sequence, seed=42),
    )
    with g.OnlineDatasetStream(request, workers=1) as stream:
        item = next(stream)
        path = tmp_path / "task.zip"
        g.save_group(path, [(item.task_id, item.task)], max_bytes=32_000_000)
        loaded = next(g.load_group(path))
        assert torch.equal(loaded.targets, item.task.targets)
        assert loaded.recipe_json == item.task.recipe_json
        stream.acknowledge(item.task_id, used_for_training=False)
        assert stream.state_dict()["trained"] == 0
    assert g.run_generation(request, tmp_path / "saved").completed == 1
    assert g.run_generation(request, tmp_path / "saved").attempted == 0
