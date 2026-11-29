"""Independent order, support isolation and retained ordered-observation transport."""

import copy
import json
from dataclasses import replace
from pathlib import Path
from typing import Literal

import numpy as np
import pytest
import torch

from r0.modules import generation as g
from r0.modules import priors as p
from r0.modules.priors.lib.observation_sequence_evaluation import observation_stage_rng


def source(task_type: Literal["regression", "binary", "multiclass"] = "regression"):
    return p.generate_task(
        p.LinearRecipe(
            rows=16,
            context_rows=8,
            features=2,
            signal_features=2,
            active_features=2,
            task_type=task_type,
            classes={"regression": 0, "binary": 2, "multiclass": 3}[task_type],
        ),
        seed=30,
        task_id=7,
    )


def mask(probability: float = 0):
    return p.MaskObservationStage(p.MissingnessPlan("mcar", (0,), probability=probability))


def measurement(kind: str, **kwargs: float):
    return p.MeasurementObservationStage((p.MeasurementStage(kind, (0,), tuple(kwargs.items())),))


def receipts(task: p.TrainingTask):
    assert task.observation_truth is not None
    return json.loads(task.observation_truth.record_json)["stages"]


def test_independent_noncommuting_order_oracle():
    base = source()
    raw = base.inputs.numpy()
    a, b = measurement("affine", scale=2, shift=1), measurement("clip", lower=-0.5, upper=0.5)
    for stages, wanted in [
        ((a, b), np.clip(2 * raw[:, 0] + 1, -0.5, 0.5)),
        ((b, a), 2 * np.clip(raw[:, 0], -0.5, 0.5) + 1),
    ]:
        task = p.observe_sequence(base, p.ObservationSequence((*stages, mask())), seed=42)
        np.testing.assert_array_equal(task.inputs[:, 0].numpy(), wanted)
        np.testing.assert_array_equal(task.inputs[:, 1].numpy(), raw[:, 1])
    first = p.observe_sequence(base, p.ObservationSequence((a, b, mask())), seed=42)
    second = p.observe_sequence(base, p.ObservationSequence((b, a, mask())), seed=42)
    assert not torch.equal(first.inputs, second.inputs)
    assert first.source_task_id != second.source_task_id


def test_moments_after_measurement_fit_only_current_support():
    base = source()
    stages = (
        measurement("clip", lower=-0.5, upper=0.5),
        p.MomentObservationStage((p.SupportMomentSpec(0),)),
        mask(),
    )
    sequence = p.ObservationSequence(stages)
    task = p.observe_sequence(base, sequence, seed=42)
    raw = np.clip(base.inputs[:, 0].numpy(), -0.5, 0.5)
    support = raw[base.context_indices.numpy()]
    expected = (raw - support.mean()) / max(support.std(ddof=0), 1e-8)
    np.testing.assert_allclose(task.inputs[:, 0].numpy(), expected, rtol=0, atol=1e-15)
    changed = base.inputs.clone()
    changed[base.query_indices, 0] = 1e20
    alternate = p.observe_sequence(replace(base, inputs=changed), sequence, seed=42)
    assert receipts(task)[1]["fit"] == receipts(alternate)[1]["fit"]


def test_repeated_stochastic_occurrences_have_independent_explicit_streams():
    base = source()
    noise = measurement("gaussian-noise", scale=0.3)
    task = p.observe_sequence(base, p.ObservationSequence((noise, noise, mask())), seed=42)
    expected = base.inputs[:, 0].numpy().copy()
    for index in (0, 1):
        words = [0x4F425351, 1, 4, 42, 0, 30, 0, 7, 0, index, 0]
        rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence(words)))
        expected += 0.3 * rng.normal(size=(16, 1))[:, 0]
    np.testing.assert_allclose(task.inputs[:, 0].numpy(), expected, rtol=0, atol=1e-15)
    assert receipts(task)[0]["initial"] != receipts(task)[1]["initial"]
    assert (
        observation_stage_rng(1, 2**32, 0, 0).bit_generator.state
        != observation_stage_rng(1, 0, 1, 0).bit_generator.state
    )


@pytest.mark.parametrize("task_type", ["regression", "binary", "multiclass"])
def test_public_saved_roundtrip_and_source_restoration(
    task_type: Literal["regression", "binary", "multiclass"], tmp_path: Path
):
    base = source(task_type)
    noise = (
        p.TargetNoisePlan("gaussian", scale=0.2)
        if task_type == "regression"
        else p.TargetNoisePlan("symmetric-flip", probability=0.3)
    )
    sequence = p.ObservationSequence(
        (
            p.TargetNoiseObservationStage(noise),
            measurement("tanh"),
            mask(0.4),
            p.ImputationObservationStage((p.ImputationSpec(0),)),
            p.MomentObservationStage((p.SupportMomentSpec(0),)),
        )
    )
    decoded = p.observation_sequence_from_dict(
        json.loads(json.dumps(p.observation_sequence_record(sequence)))
    )
    assert decoded == sequence
    task = p.observe_sequence(base, decoded, seed=42)
    p.validate_observation_sequence(task)
    restored = p.restore_observation_source(task)
    assert restored.recipe_json == base.recipe_json
    assert restored.source_task_id == base.source_task_id
    assert torch.equal(restored.inputs, base.inputs)
    assert torch.equal(restored.targets, base.targets)
    path = tmp_path / "sequence.zip"
    g.save_group(path, [(7, task)], max_bytes=32_000_000)
    loaded = next(g.load_group(path))
    p.validate_observation_sequence(loaded)
    assert loaded.recipe_json == task.recipe_json
    torch.testing.assert_close(loaded.inputs, task.inputs, rtol=0, atol=0, equal_nan=True)


def test_schema_transition_is_current_and_not_silently_reordered():
    encode = p.EncodingObservationStage((p.ColumnEncoding(0, "binary", (0.0,), ("no", "yes")),))
    with pytest.raises(ValueError, match="continuous"):
        p.observe_sequence(
            source(), p.ObservationSequence((encode, measurement("tanh"), mask())), seed=42
        )
    unaffected = p.MomentObservationStage((p.SupportMomentSpec(1),))
    task = p.observe_sequence(
        source(), p.ObservationSequence((encode, unaffected, mask())), seed=42
    )
    assert task.feature_schema[0].kind == "binary"
    assert {float(value) for value in task.inputs[:, 0]} <= {0.0, 1.0}


def test_mask_barrier_and_hidden_values_do_not_calibrate_imputation():
    base = source()
    with pytest.raises(ValueError, match="complete immediate imputation"):
        p.observe_sequence(base, p.ObservationSequence((mask(1), measurement("tanh"))), seed=42)
    sequence = p.ObservationSequence(
        (mask(0.4), p.ImputationObservationStage((p.ImputationSpec(0),)), measurement("tanh"))
    )
    first = p.observe_sequence(base, sequence, seed=42)
    # MCAR uses the stage address; hidden values cannot affect the support fit.
    before_fill = p.observe_sequence(base, p.ObservationSequence((mask(0.4),)), seed=42)
    assert before_fill.missing_mask is not None
    changed = base.inputs.clone()
    changed[before_fill.missing_mask] = 1e30
    second = p.observe_sequence(replace(base, inputs=changed), sequence, seed=42)
    assert torch.equal(first.inputs, second.inputs)
    assert receipts(first)[1]["fit"]["fits"] == receipts(second)[1]["fit"]["fits"]
    with pytest.raises(ValueError, match="one mask"):
        p.ObservationSequence((mask(), mask()))
    with pytest.raises(ValueError, match="immediate"):
        p.ObservationSequence((p.ImputationObservationStage((p.ImputationSpec(0),)), mask()))


def test_all_regression_stage_families_and_support_only_quantiles():
    sequence = p.ObservationSequence(
        (
            p.QueryShiftObservationStage((p.QueryShiftSpec(0, offset=0.5),)),
            p.QuantileObservationStage((p.QuantileColumnSpec(0),)),
            p.TargetTransformObservationStage(p.SupportTargetTransformPlan()),
            p.ConfoundingObservationStage(p.LatentConfoundingPlan((0,), ((0.3,),), (0.2,))),
            p.TargetNoiseObservationStage(p.TargetNoisePlan("gaussian", scale=0.1)),
            p.MomentObservationStage((p.SupportMomentSpec(0),)),
            p.EncodingObservationStage((p.ColumnEncoding(1, "binary", (0.0,), ("no", "yes")),)),
            mask(0.1),
        )
    )
    base = source()
    task = p.observe_sequence(base, sequence, seed=42)
    p.validate_observation_sequence(task)
    altered = base.inputs.clone()
    altered[base.query_indices, 0] = 1000
    other = p.observe_sequence(replace(base, inputs=altered), sequence, seed=42)
    assert receipts(task)[1]["fit"] == receipts(other)[1]["fit"]


def test_receipt_and_tensor_mutations_reject():
    task = p.observe_sequence(
        source(), p.ObservationSequence((measurement("tanh"), mask())), seed=42
    )
    with pytest.raises(ValueError, match="output tensors"):
        replace(task, inputs=task.inputs + 1)
    assert task.observation_truth is not None
    raw = json.loads(task.observation_truth.record_json)
    broken = copy.deepcopy(raw)
    broken["stages"].reverse()
    with pytest.raises(ValueError, match="receipts|order|identity"):
        replace(
            task, observation_truth=replace(task.observation_truth, record_json=json.dumps(broken))
        )
    controls = p.observation_sequence_record(p.ObservationSequence((mask(),)))
    controls["stages"][0]["extra"] = True
    with pytest.raises(ValueError, match="fields"):
        p.observation_sequence_from_dict(controls)
    with pytest.raises(ValueError, match="nested"):
        p.observe_sequence(task, p.ObservationSequence((mask(),)), seed=42)


def test_public_inspection_preserves_order_and_missing_cell_truth():
    sequence = p.ObservationSequence(
        (
            measurement("gaussian-noise", scale=0.2),
            p.MomentObservationStage((p.SupportMomentSpec(0),)),
            mask(0.4),
        )
    )
    task = p.observe_sequence(source(), sequence, seed=42)
    graph = p.explain_generation(task, [15, 0, 15])
    assert graph["kind"] == "observation_sequence"
    assert graph["signal_max_error"] == graph["target_max_error"] == 0
    stages = [node for node in graph["nodes"] if node["id"].startswith("observation-stage-")]
    assert [node["parameters"]["kind"] for node in stages] == ["measurements", "moments", "mask"]
    assert stages[-1]["values"][0] == stages[-1]["values"][2]
    assert task.missing_mask is not None
    for row_index, original in enumerate((15, 0, 15)):
        for column in range(2):
            assert (stages[-1]["values"][row_index][column] is None) == bool(
                task.missing_mask[original, column]
            )


def test_partial_imputation_is_terminal_and_can_be_saved(tmp_path: Path):
    base = source()
    masking = p.MaskObservationStage(p.MissingnessPlan("mcar", (0, 1), probability=0.4))
    fills = p.ImputationObservationStage((p.ImputationSpec(0),))
    sequence = p.ObservationSequence((masking, fills))
    task = p.observe_sequence(base, sequence, seed=42)
    assert task.missing_mask is not None
    assert task.missing_mask[:, 1].any()
    assert not task.missing_mask[:, 0].any()
    with pytest.raises(ValueError, match="complete immediate imputation"):
        p.observe_sequence(
            base, p.ObservationSequence((masking, fills, measurement("tanh"))), seed=42
        )
    path = tmp_path / "partial.zip"
    g.save_group(path, [(7, task)], max_bytes=32_000_000)
    saved = next(g.load_group(path))
    p.validate_observation_sequence(saved)
    torch.testing.assert_close(saved.inputs, task.inputs, equal_nan=True, rtol=0, atol=0)


def test_original_target_mask_driver_survives_target_stage_order():
    base = source()
    masking = p.MaskObservationStage(p.MissingnessPlan("mnar-target", (0,), slope=2))

    def observed(offset: float):
        transform = p.TargetTransformObservationStage(
            p.TargetTransformPlan((p.MeasurementStage("affine", (0,), (("shift", offset),)),))
        )
        return p.observe_sequence(base, p.ObservationSequence((transform, masking)), seed=42)

    first, second = observed(0), observed(100)
    assert first.missing_mask is not None
    assert second.missing_mask is not None
    assert torch.equal(first.missing_mask, second.missing_mask)
    assert not torch.equal(first.targets, second.targets)
    assert first.observation_truth is not None
    assert first.observation_truth.driver is not None
    assert torch.equal(first.observation_truth.driver, base.targets)
    with pytest.raises(ValueError, match="driver differs"):
        replace(first, observation_truth=replace(first.observation_truth, driver=base.targets + 1))
    latent = torch.linspace(-2, 2, 16, dtype=torch.float64)
    task = p.observe_sequence(
        base,
        p.ObservationSequence(
            (p.MaskObservationStage(p.MissingnessPlan("mnar-latent", (0,), slope=2)),)
        ),
        seed=42,
        latent=latent,
        latent_provenance="authored scalar driver",
    )
    p.validate_observation_sequence(task)


def test_budget_admission_precedes_kernel_and_preserves_source(monkeypatch: pytest.MonkeyPatch):
    import r0.modules.priors.lib.observation_sequence_evaluation as evaluation

    base = source()
    original = base.inputs.clone()

    def forbidden(*args: object, **kwargs: object):
        raise AssertionError("kernel ran before sequence admission")

    monkeypatch.setattr(evaluation, "draw_measurements", forbidden)
    sequence = p.ObservationSequence(
        (measurement("gaussian-noise"), mask()), limits=p.CausalLimits(working_bytes=150000)
    )
    with pytest.raises(ValueError, match="aggregate workspace"):
        p.observe_sequence(base, sequence, seed=42)
    assert torch.equal(base.inputs, original)
    with pytest.raises(ValueError, match="limit"):
        p.observation_sequence_from_dict(
            p.observation_sequence_record(p.ObservationSequence((mask(),))),
            limits=p.CausalLimits(parameters=1),
        )


def test_target_mixture_then_support_transform_uses_current_targets():
    base = source()
    mixture = p.TargetMixtureNoisePlan(
        (p.TargetNoiseComponent(1.0, location=7.0, scale=0, family="point"),)
    )
    sequence = p.ObservationSequence(
        (
            p.TargetNoiseObservationStage(mixture),
            p.TargetTransformObservationStage(p.SupportTargetTransformPlan()),
            mask(),
        )
    )
    task = p.observe_sequence(base, sequence, seed=42)
    transformed = base.targets.numpy() + 7
    support = transformed[base.context_indices.numpy()]
    expected = (transformed - support.mean()) / max(support.std(ddof=0), 1e-8)
    np.testing.assert_allclose(task.targets.numpy(), expected, rtol=0, atol=1e-14)
    assert task.target_origin == "observed-target-v1"
    invalid = p.observation_sequence_record(sequence)
    invalid["stages"][0]["controls"].pop("plan")
    with pytest.raises(ValueError, match="malformed|object"):
        p.observation_sequence_from_dict(invalid)


@pytest.mark.parametrize("target_only", [False, True])
def test_zero_mask_has_no_implicit_stage_or_random_draw(target_only: bool, tmp_path: Path):
    stage = (
        p.TargetTransformObservationStage(p.SupportTargetTransformPlan())
        if target_only
        else measurement("tanh")
    )
    sequence = p.ObservationSequence((stage,))
    task = p.observe_sequence(source(), sequence, seed=42)
    assert task.missing_mask is not None
    assert not task.missing_mask.any()
    assert task.observation_truth is not None
    assert not task.observation_truth.probabilities.any()
    records = receipts(task)
    assert len(records) == 1
    assert records[0]["initial"] == records[0]["final"]
    path = tmp_path / "complete.zip"
    g.save_group(path, [(7, task)], max_bytes=32_000_000)
    saved = next(g.load_group(path))
    assert p.explain_generation(saved, [15, 0])["target_max_error"] == 0
    with pytest.raises(ValueError, match="unused"):
        p.observe_sequence(
            source(),
            sequence,
            seed=42,
            latent=torch.zeros(16, dtype=torch.float64),
            latent_provenance="unused",
        )
