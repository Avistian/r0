"""Inspection certifies only observed-input class laws it can justify."""

import math
from pathlib import Path

import numpy as np
import pytest

from r0.modules import priors as p


def test_affine_nuisance_projection_reports_literal_binary_conditional() -> None:
    source = p.generate_task(
        p.LinearRecipe(
            rows=16,
            context_rows=8,
            features=2,
            signal_features=1,
            active_features=1,
            task_type="binary",
            classes=2,
        ),
        seed=3,
        task_id=7,
    )
    sequence = p.ObservationSequence(
        (
            p.MeasurementObservationStage(
                (p.MeasurementStage("affine", (0,), (("scale", 2.0), ("shift", 3.0))),)
            ),
            p.ColumnProjectionObservationStage(p.ColumnProjectionPlan((0,))),
        )
    )
    task = p.observe_sequence(source, sequence, seed=4)
    rows = [int(v) for v in source.query_indices[:2]]
    report = p.explain_generation(task, rows)["observed_class_probabilities"]
    expected: list[list[float]] = []
    for row in rows:
        x = (float(task.inputs[row, 0]) - 3.0) / 2.0
        positive = 1.0 / (1.0 + math.exp(x))  # Frozen fixture has coefficient -1.
        expected.append([1.0 - positive, positive])
    assert report["status"] == "EXACT_FROZEN_MECHANISM"
    assert report["row_indices"] == rows
    assert report["conditioning"] == "frozen source mechanism and retained observation controls"
    np.testing.assert_allclose(report["probabilities"], expected, rtol=1e-14, atol=1e-14)
    assert task.probabilities is None  # The legacy archived task is unchanged.


def test_floating_affine_collapse_is_not_certified_as_observed_conditional() -> None:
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
        task_id=7,
    )
    task = p.observe_sequence(
        source,
        p.ObservationSequence(
            (
                p.MeasurementObservationStage(
                    (p.MeasurementStage("affine", (0,), (("scale", 1e-300), ("shift", 1.0))),)
                ),
            )
        ),
        seed=4,
    )
    report = p.explain_generation(task, [int(v) for v in source.query_indices[:2]])[
        "observed_class_probabilities"
    ]
    assert report["status"] == "UNAVAILABLE"
    assert report["reason"] == "affine-roundtrip-loss"
    assert report["probabilities"] is None


def test_zero_separation_multiclass_law_survives_active_column_projection() -> None:
    source = p.generate_task(
        p.LinearRecipe(
            rows=16,
            context_rows=8,
            features=2,
            signal_features=1,
            active_features=1,
            task_type="multiclass",
            classes=3,
            separation=0.0,
            class_offsets=(0.0, math.log(2.0), math.log(3.0)),
        ),
        seed=3,
        task_id=7,
    )
    task = p.observe_sequence(
        source,
        p.ObservationSequence((p.ColumnProjectionObservationStage(p.ColumnProjectionPlan((1,))),)),
        seed=4,
    )
    report = p.explain_generation(task, [int(v) for v in source.query_indices[:2]])[
        "observed_class_probabilities"
    ]
    assert report["status"] == "EXACT_FROZEN_MECHANISM"
    np.testing.assert_allclose(
        report["probabilities"], [[1 / 6, 2 / 6, 3 / 6]] * 2, rtol=1e-14, atol=1e-14
    )


def test_native_direct_logits_are_recomputed_from_observed_parent() -> None:
    recipe = p.NativeCausalRecipe(
        p.LinearRecipe(
            rows=16,
            context_rows=8,
            features=1,
            signal_features=1,
            active_features=1,
            task_type="binary",
            classes=2,
        ),
        (
            p.NativeCausalNode(
                p.FunctionalCausalNode(
                    (), p.FrozenLinearFunction(((1.0,),)), p.JointRootBase("gaussian", 1)
                )
            ),
            p.NativeCausalNode(
                p.FunctionalCausalNode((0,), p.FrozenLinearFunction(((0.0,), (2.0,)))),
                p.FrequencyVariableDomain(
                    "binary", ("no", "yes"), "softmax", temperature=2.0, frequencies=(0.25, 0.75)
                ),
            ),
        ),
        ((0, 0),),
        (1, 0),
    )
    source = p.generate_task(recipe, seed=3, task_id=7)
    task = p.observe_sequence(
        source,
        p.ObservationSequence(
            (
                p.MeasurementObservationStage(
                    (p.MeasurementStage("affine", (0,), (("scale", -2.0), ("shift", 3.0))),)
                ),
                p.ColumnProjectionObservationStage(p.ColumnProjectionPlan((0,))),
            )
        ),
        seed=4,
    )
    rows = [int(v) for v in source.query_indices[:2]]
    report = p.explain_generation(task, rows)["observed_class_probabilities"]
    expected: list[list[float]] = []
    for row in rows:
        x = (float(task.inputs[row, 0]) - 3.0) / -2.0
        positive = 3.0 * math.exp(x) / (1.0 + 3.0 * math.exp(x))
        expected.append([1.0 - positive, positive])
    assert report["status"] == "EXACT_FROZEN_MECHANISM"
    assert report["classes"] == ["no", "yes"]
    np.testing.assert_allclose(report["probabilities"], expected, rtol=1e-14, atol=1e-14)


def test_source_quality_projection_keeps_selection_conditioning_unavailable(tmp_path: Path) -> None:
    import json
    from dataclasses import replace

    from r0.modules import generation as g

    template = g.request_from_dict(
        json.loads(Path("configs/generation/quality-dynamic-native.json").read_text())
    )
    assert template.construction is not None
    source = g.request_from_dict(json.loads(template.construction.controls_json)["source"])
    source = replace(
        source,
        observation=g.OrderedObservationRequest.from_sequence(
            p.ObservationSequence(
                (
                    p.MeasurementObservationStage(
                        (p.MeasurementStage("affine", (0,), (("scale", 2.0),)),)
                    ),
                )
            )
        ),
    )
    request = g.source_quality_request(
        source,
        p.SourceQualityPolicy("op", signal_check=False, require_class_match=False, max_attempts=2),
        retry_seed=73,
        project_observed_columns=True,
    )
    result = g.run_generation(request, tmp_path)
    assert result.completed == 1
    assert result.failed == 0
    task = next(g.load_group(next(tmp_path.rglob("*.zip"))))
    with pytest.raises(ValueError, match="quality retry inspection requires"):
        p.explain_generation(task, [int(v) for v in task.query_indices[:2]])
    assert task.probabilities is None


@pytest.mark.parametrize("kind", ["active-drop", "nonlinear", "zero-scale"])
def test_unknown_or_lossy_input_law_is_unavailable(kind: str) -> None:
    source = p.generate_task(
        p.LinearRecipe(
            rows=16,
            context_rows=8,
            features=2,
            signal_features=1,
            active_features=1,
            task_type="binary",
            classes=2,
        ),
        seed=3,
        task_id=7,
    )
    if kind == "active-drop":
        sequence = p.ObservationSequence(
            (p.ColumnProjectionObservationStage(p.ColumnProjectionPlan((1,))),)
        )
        reason = "active-source-column-unobserved"
    else:
        stage = (
            p.MeasurementStage("tanh", (0,))
            if kind == "nonlinear"
            else p.MeasurementStage("affine", (0,), (("scale", 0.0),))
        )
        sequence = p.ObservationSequence((p.MeasurementObservationStage((stage,)),))
        reason = (
            "unsupported-observation-stage" if kind == "nonlinear" else "noninvertible-affine-map"
        )
    task = p.observe_sequence(source, sequence, seed=4)
    report = p.explain_generation(task, [0])["observed_class_probabilities"]
    assert report["status"] == "UNAVAILABLE"
    assert report["reason"] == reason
    assert report["probabilities"] is None


def test_permuted_columns_and_archive_keep_the_same_multiclass_law(tmp_path: Path) -> None:
    from r0.modules import generation as g

    source = p.generate_task(
        p.LinearRecipe(
            rows=16,
            context_rows=8,
            features=3,
            signal_features=2,
            active_features=2,
            task_type="multiclass",
            classes=3,
        ),
        seed=17,
        task_id=7,
    )
    task = p.observe_sequence(
        source,
        p.ObservationSequence(
            (
                p.MeasurementObservationStage(
                    (p.MeasurementStage("affine", (0, 1), (("scale", -2.0), ("shift", 3.0))),)
                ),
                p.ColumnProjectionObservationStage(p.ColumnProjectionPlan((1, 0))),
            )
        ),
        seed=4,
    )
    rows = [int(v) for v in source.query_indices[:3]]
    report = p.explain_generation(task, rows)["observed_class_probabilities"]
    assert report["status"] == "EXACT_FROZEN_MECHANISM"
    assert source.probabilities is not None
    np.testing.assert_allclose(
        report["probabilities"], source.probabilities[rows].numpy(), rtol=1e-14, atol=1e-14
    )
    path = tmp_path / "observed.zip"
    g.save_group(path, [(7, task)], max_bytes=1_000_000)
    loaded = next(g.load_group(path))
    assert p.explain_generation(loaded, rows)["observed_class_probabilities"] == report
    assert loaded.recipe_json == task.recipe_json
    assert loaded.probabilities is None


@pytest.mark.parametrize("case", ["hidden-parent", "target-noise", "target-descendant"])
def test_native_latent_or_label_informative_features_are_not_certified(case: str) -> None:
    noisy = (1.0, 1.0) if case == "target-noise" else ()
    root = p.NativeCausalNode(
        p.FunctionalCausalNode(
            (), p.FrozenLinearFunction(((1.0,),)), p.JointRootBase("gaussian", 1)
        )
    )
    target = p.NativeCausalNode(
        p.FunctionalCausalNode((0,), p.FrozenLinearFunction(((0.0,), (1.0,))), noise_scale=noisy),
        p.VariableDomain("binary", ("no", "yes"), "softmax"),
    )
    third = (
        p.NativeCausalNode(p.FunctionalCausalNode((1,), p.FrozenLinearFunction(((0.0, 1.0),))))
        if case == "target-descendant"
        else root
    )
    refs = (
        ((0, 0), (2, 0))
        if case == "target-descendant"
        else (((2, 0),) if case == "hidden-parent" else ((0, 0),))
    )
    recipe = p.NativeCausalRecipe(
        p.LinearRecipe(
            rows=16,
            context_rows=8,
            features=len(refs),
            signal_features=len(refs),
            active_features=len(refs),
            task_type="binary",
            classes=2,
        ),
        (root, target, third),
        refs,
        (1, 0),
    )
    source = p.generate_task(recipe, seed=3, task_id=7)
    task = p.observe_sequence(
        source,
        p.ObservationSequence((p.ColumnProjectionObservationStage(p.ColumnProjectionPlan((0,))),)),
        seed=4,
    )
    report = p.explain_generation(task, [0])["observed_class_probabilities"]
    assert report["status"] == "UNAVAILABLE"
    assert (
        report["reason"]
        == {
            "hidden-parent": "native-parent-unobserved",
            "target-noise": "unsupported-native-target-law",
            "target-descendant": "target-descendant-observed",
        }[case]
    )
    assert report["probabilities"] is None


def test_tiny_affine_loss_amplified_by_native_logits_is_refused() -> None:
    recipe = p.NativeCausalRecipe(
        p.LinearRecipe(
            rows=16,
            context_rows=8,
            features=1,
            signal_features=1,
            active_features=1,
            task_type="binary",
            classes=2,
        ),
        (
            p.NativeCausalNode(
                p.FunctionalCausalNode(
                    (), p.FrozenLinearFunction(((1e-16,),)), p.JointRootBase("gaussian", 1)
                )
            ),
            p.NativeCausalNode(
                p.FunctionalCausalNode((0,), p.FrozenLinearFunction(((0.0,), (1e16,)))),
                p.VariableDomain("binary", ("no", "yes"), "softmax"),
            ),
        ),
        ((0, 0),),
        (1, 0),
    )
    source = p.generate_task(recipe, seed=3, task_id=7)
    task = p.observe_sequence(
        source,
        p.ObservationSequence(
            (
                p.MeasurementObservationStage(
                    (p.MeasurementStage("affine", (0,), (("scale", 1e-300), ("shift", 1.0))),)
                ),
            )
        ),
        seed=4,
    )
    report = p.explain_generation(task, [int(v) for v in source.query_indices[:2]])[
        "observed_class_probabilities"
    ]
    assert report["status"] == "UNAVAILABLE"
    assert report["reason"] == "affine-logit-error-bound"
    assert report["probabilities"] is None
