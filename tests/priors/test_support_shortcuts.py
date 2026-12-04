"""Synthetic shortcut equations use original labels and only support fit statistics."""

import numpy as np
import torch

from r0.modules import priors as p


def test_literal_shortcut_and_query_changes_do_not_change_support_fit():
    plan = p.SupportShortcutPlan(columns=(1,), strength=2.0, query_multiplier=-0.5, noise_scale=0.0)
    x = torch.zeros((4, 2), dtype=torch.float64)
    y = torch.tensor([1.0, 3.0, 5.0, 7.0], dtype=torch.float64)
    context = torch.tensor([0, 1])
    query = torch.tensor([2, 3])
    result, receipt = p.apply_support_shortcuts(
        plan, x, y, context, query, rng=np.random.default_rng(7), task_type="regression"
    )
    torch.testing.assert_close(
        result[:, 1], torch.tensor([-2.0, 2.0, -3.0, -5.0], dtype=torch.float64), rtol=0, atol=0
    )
    changed = y.clone()
    changed[query] += 100
    alternative, fit = p.apply_support_shortcuts(
        plan, x, changed, context, query, rng=np.random.default_rng(7), task_type="regression"
    )
    assert receipt["calibration"] == fit["calibration"]
    torch.testing.assert_close(result[context], alternative[context], rtol=0, atol=0)
    assert not torch.equal(result[query], alternative[query])


def test_sequence_uses_original_labels_even_after_subgroup_target_effects():
    from dataclasses import replace

    import pytest

    source = p.generate_linear(
        p.LinearRecipe(rows=16, context_rows=8, features=3, signal_features=2, active_features=2),
        seed=3,
        task_id=1,
    )
    plan = p.SupportShortcutPlan(columns=(1,), strength=2.0, query_multiplier=-0.5, noise_scale=0.0)
    sequence = p.ObservationSequence(
        (
            p.SubgroupObservationStage(
                p.SubgroupObservationPlan(column=2, weights=(1,), intercepts=(100.0,))
            ),
            p.SupportShortcutObservationStage(plan),
        )
    )
    observed = p.observe_sequence(source, sequence, seed=7)
    expected, _ = p.apply_support_shortcuts(
        plan,
        source.inputs,
        source.targets,
        source.context_indices,
        source.query_indices,
        rng=np.random.default_rng(7),
        task_type="regression",
    )
    torch.testing.assert_close(observed.inputs[:, 1], expected[:, 1], rtol=0, atol=0)
    torch.testing.assert_close(observed.targets, source.targets + 100, rtol=0, atol=0)
    restored = p.restore_observation_source(observed)
    torch.testing.assert_close(restored.targets, source.targets, rtol=0, atol=0)
    with pytest.raises(ValueError, match="output tensors"):
        replace(observed, inputs=observed.inputs + torch.tensor([0.0, 1.0, 0.0]))


def test_constant_support_kept_and_noise_matches_independent_draws():
    plan = p.SupportShortcutPlan(columns=(1,), strength=0.0, noise_scale=0.25)
    x = torch.zeros((4, 2), dtype=torch.float64)
    y = torch.ones(4, dtype=torch.float64)
    expected = np.random.default_rng(42).standard_normal((4, 1)) * 0.25
    result, receipt = p.apply_support_shortcuts(
        plan,
        x,
        y,
        torch.tensor([0, 2]),
        torch.tensor([1, 3]),
        rng=np.random.default_rng(42),
        task_type="regression",
    )
    np.testing.assert_array_equal(result[:, 1].numpy(), expected[:, 0])
    assert receipt["calibration"]["population_std"] == 0
    assert receipt["calibration"]["effective_scale"] == plan.scale_floor


def test_bad_partition_and_late_overflow_leave_rng_unchanged():
    import copy

    import pytest

    rng = np.random.default_rng(3)
    initial = copy.deepcopy(rng.bit_generator.state)
    plan = p.SupportShortcutPlan(columns=(1,), strength=1e308, query_multiplier=1.0)
    x = torch.zeros((4, 2), dtype=torch.float64)
    y = torch.tensor([0.0, 1.0, 2.0, 1e308], dtype=torch.float64)
    with pytest.raises(ValueError, match="partition"):
        p.apply_support_shortcuts(
            plan, x, y, torch.tensor([0, 1]), torch.tensor([0, 3]), rng=rng, task_type="regression"
        )
    assert rng.bit_generator.state == initial
    with pytest.raises(p.NumericalGenerationError, match="shortcut"):
        p.apply_support_shortcuts(
            plan, x, y, torch.tensor([0, 1]), torch.tensor([2, 3]), rng=rng, task_type="regression"
        )
    assert rng.bit_generator.state == initial


def test_classification_shortcuts_keep_labels_and_restore_source_probabilities():
    from dataclasses import replace

    import pytest

    for task_type, classes in (("binary", 2), ("multiclass", 3)):
        source = p.generate_linear(
            p.LinearRecipe(
                rows=16,
                context_rows=8,
                features=2,
                signal_features=2,
                active_features=2,
                task_type="binary" if task_type == "binary" else "multiclass",
                classes=classes,
            ),
            seed=3,
            task_id=1,
        )
        plan = p.SupportShortcutPlan(columns=(1,), noise_scale=0.0)
        sequence = p.ObservationSequence((p.SupportShortcutObservationStage(plan),))
        observed = p.observe_sequence(source, sequence, seed=7)
        assert observed.task_type == source.task_type
        assert observed.classes == source.classes
        torch.testing.assert_close(observed.targets, source.targets, rtol=0, atol=0)
        assert observed.probabilities is None
        restored = p.restore_observation_source(observed)
        assert restored.probabilities is not None
        assert source.probabilities is not None
        torch.testing.assert_close(restored.probabilities, source.probabilities, rtol=0, atol=0)
        with pytest.raises(ValueError, match="output tensors"):
            replace(observed, probabilities=source.probabilities)
