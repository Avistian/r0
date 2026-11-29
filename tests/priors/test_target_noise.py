"""Independent noise and transition oracles preserve original values and RNG state."""

import numpy as np
import pytest

from r0.modules import priors as p
from r0.modules.priors.lib.generator_snapshot import snapshot_generator


@pytest.mark.parametrize("kind", ["gaussian", "laplace", "student-t"])
def test_regression_noise_in_original_units(kind: str) -> None:
    original = np.array([-2.0, 0.0, 3.0])
    plan = p.TargetNoisePlan(kind, scale=0.4, heteroscedasticity=0.5)
    rng = np.random.default_rng(29)
    actual, probs, receipt = p.draw_target_noise(
        plan, original, classes=0, probabilities=None, rng=rng
    )
    oracle = np.random.default_rng(29)
    draws = (
        oracle.normal(size=3)
        if kind == "gaussian"
        else oracle.laplace(size=3)
        if kind == "laplace"
        else oracle.standard_t(3, size=3)
    )
    expected = original + np.array([0.8, 0.4, 1.0]) * draws
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(original, [-2.0, 0.0, 3.0])
    assert probs is None
    assert snapshot_generator(rng) == snapshot_generator(oracle)
    assert receipt["events"] == 3


@pytest.mark.parametrize("kind", ["uniform-replacement", "symmetric-flip"])
def test_label_events_and_observed_probabilities(kind: str) -> None:
    y = np.array([0, 1, 2, 1, 0, 2], dtype=np.int64)
    prob = np.tile([0.1, 0.2, 0.7], (6, 1))
    plan = p.TargetNoisePlan(kind, probability=0.7)
    actual, observed, receipt = p.draw_target_noise(
        plan, y, classes=3, probabilities=prob, rng=np.random.default_rng(29)
    )
    oracle = np.random.default_rng(29)
    gate = oracle.random(6) < 0.7
    picks = oracle.integers(3 if kind == "uniform-replacement" else 2, size=6)
    expected = y.copy()
    for i in range(6):
        options = (
            list(range(3)) if kind == "uniform-replacement" else [c for c in range(3) if c != y[i]]
        )
        if gate[i]:
            expected[i] = options[picks[i]]
    np.testing.assert_array_equal(actual, expected)
    expected_prob = 0.3 * prob + (0.7 / 3 if kind == "uniform-replacement" else 0.35 * (1 - prob))
    assert observed is not None
    np.testing.assert_allclose(observed, expected_prob, rtol=0, atol=1e-15)
    assert receipt["events"] == int(gate.sum())
    assert receipt["changed"] == int((actual != y).sum())


def test_transition_is_applied_to_labels_and_distribution() -> None:
    y = np.array([0, 1, 2], dtype=np.int64)
    prob = np.array([[0.1, 0.2, 0.7]] * 3)
    plan = p.TargetNoisePlan(
        "transition", transition=((0.0, 1.0, 0.0), (0.0, 0.0, 1.0), (1.0, 0.0, 0.0))
    )
    actual, observed, receipt = p.draw_target_noise(
        plan, y, classes=3, probabilities=prob, rng=np.random.default_rng(3)
    )
    np.testing.assert_array_equal(actual, [1, 2, 0])
    assert observed is not None
    np.testing.assert_array_equal(observed, prob[:, [2, 0, 1]])
    assert receipt["events"] == receipt["changed"] == 3


def test_rejections_preserve_rng_and_no_variance_claim_for_heavy_tails() -> None:
    rng = np.random.default_rng(7)
    before = snapshot_generator(rng)
    with pytest.raises(ValueError, match="nonfinite"):
        p.draw_target_noise(
            p.TargetNoisePlan("gaussian", scale=1e308, heteroscedasticity=1e308),
            np.array([1e308]),
            classes=0,
            probabilities=None,
            rng=rng,
        )
    assert snapshot_generator(rng) == before
    with pytest.raises(ValueError, match="two classes"):
        p.draw_target_noise(
            p.TargetNoisePlan("symmetric-flip", probability=1),
            np.array([0]),
            classes=1,
            probabilities=None,
            rng=rng,
        )
    assert snapshot_generator(rng) == before
    actual, _, _ = p.draw_target_noise(
        p.TargetNoisePlan("student-t", df=1), np.zeros(4), classes=0, probabilities=None, rng=rng
    )
    assert np.isfinite(actual).all()


def test_zero_noise_and_missing_probability_oracle_are_preserved() -> None:
    rng = np.random.default_rng(1)
    original = np.array([1e308, -1e308])
    actual, _, receipt = p.draw_target_noise(
        p.TargetNoisePlan("gaussian", scale=0, heteroscedasticity=1e308),
        original,
        classes=0,
        probabilities=None,
        rng=rng,
    )
    np.testing.assert_array_equal(actual, original)
    oracle = np.random.default_rng(1)
    oracle.normal(size=2)
    assert snapshot_generator(rng) == snapshot_generator(oracle)
    assert receipt["changed"] == 0
    actual, probabilities, _ = p.draw_target_noise(
        p.TargetNoisePlan("uniform-replacement", probability=1),
        np.array([0, 1]),
        classes=2,
        probabilities=None,
        rng=rng,
    )
    assert probabilities is None
    assert np.all((actual >= 0) & (actual < 2))
