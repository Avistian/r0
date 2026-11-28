"""Independent mass/quantile arithmetic, immutable fit replay and atomic failure."""

import json
from dataclasses import asdict, replace

import numpy as np
import pytest

from r0.modules import priors as p
from r0.modules.priors.lib.generator_snapshot import GeneratorSnapshot, snapshot_generator


@pytest.mark.parametrize("engine", ["PCG64", "PCG64DXSM", "Philox", "SFC64", "MT19937"])
def test_dirichlet_quantile_fit_matches_literal_oracle(engine: str) -> None:
    prior = p.ClassFrequencyPrior((0.5, 1.0, 3.0))
    values = np.array([-4.0, -2.0, -1.0, 0.0, 1.0, 2.0, 4.0, 9.0])
    rng = np.random.Generator(getattr(np.random, engine)(31))
    oracle = np.random.Generator(getattr(np.random, engine)(31))
    masses = np.array([oracle.gamma(a) for a in prior.concentration])
    probabilities = masses / masses.sum()
    expected: list[float] = []
    for fraction in np.cumsum(probabilities)[:-1]:
        coordinate = fraction * (len(values) - 1)
        index = int(np.floor(coordinate))
        expected.append(values[index] + (coordinate - index) * (values[index + 1] - values[index]))
    fit = p.fit_class_frequencies(prior, values, rng=rng)
    np.testing.assert_allclose(fit.probabilities, probabilities, rtol=1e-14, atol=1e-15)
    np.testing.assert_allclose(fit.thresholds, expected, rtol=1e-14, atol=1e-14)
    assert fit.final == snapshot_generator(oracle) == snapshot_generator(rng)
    assert len(fit.raw) == 3
    assert p.class_frequency_fit_from_dict(json.loads(json.dumps(asdict(fit)))) == fit
    queries = np.array([-10.0, *fit.thresholds, 10.0])
    expected_codes = [sum(x >= threshold for threshold in fit.thresholds) for x in queries]
    np.testing.assert_array_equal(p.apply_class_frequencies(fit, queries), expected_codes)
    np.testing.assert_array_equal(p.apply_class_frequencies(fit, queries[:2]), expected_codes[:2])


def test_constant_calibration_preserves_absent_classes_and_ties() -> None:
    fit = p.fit_class_frequencies(
        p.ClassFrequencyPrior((1.0, 1.0, 1.0)), np.ones(16), rng=np.random.default_rng(8)
    )
    assert fit.thresholds == (1.0, 1.0)
    np.testing.assert_array_equal(
        p.apply_class_frequencies(fit, np.array([0.0, 1.0, 2.0])), [0, 2, 2]
    )
    with pytest.raises(ValueError, match="replay"):
        p.apply_class_frequencies(replace(fit, thresholds=(0.0, 1.0)), np.ones(2))


def test_late_failure_and_underflow_restore_rng(monkeypatch: pytest.MonkeyPatch) -> None:
    rng = np.random.default_rng(5)
    initial = snapshot_generator(rng)
    with pytest.raises(ValueError, match="Dirichlet"):
        p.fit_class_frequencies(p.ClassFrequencyPrior((1e-300, 1e-300)), np.ones(4), rng=rng)
    assert snapshot_generator(rng) == initial

    def fail(*args: object, **kwargs: object) -> None:
        raise ValueError("late quantile failure")

    monkeypatch.setattr(np, "quantile", fail)
    with pytest.raises(ValueError, match="late quantile"):
        p.fit_class_frequencies(p.ClassFrequencyPrior((1.0, 2.0)), np.ones(4), rng=rng)
    assert snapshot_generator(rng) == initial


def test_decoder_rejects_bad_geometry_before_restoring_rng(monkeypatch: pytest.MonkeyPatch) -> None:
    fit = p.fit_class_frequencies(
        p.ClassFrequencyPrior((1.0, 2.0)),
        np.arange(8, dtype=np.float64),
        rng=np.random.default_rng(5),
    )
    record = asdict(fit)
    record["calibration"] = ()

    def forbidden(*args: object, **kwargs: object) -> None:
        raise AssertionError("RNG must not be restored")

    monkeypatch.setattr(GeneratorSnapshot, "restore", forbidden)
    with pytest.raises(ValueError, match="limits"):
        p.class_frequency_fit_from_dict(record)


@pytest.mark.parametrize(
    "alpha", [(), (1.0,), (0.0, 1.0), (-1.0, 1.0), (float("nan"), 1.0), (True, 1.0)]
)
def test_invalid_concentrations_rejected(alpha: tuple[float, ...]) -> None:
    with pytest.raises(ValueError, match="concentrations"):
        p.ClassFrequencyPrior(alpha)


def test_extreme_threshold_failure_restores_rng() -> None:
    rng = np.random.default_rng(1)
    initial = snapshot_generator(rng)
    with pytest.raises(ValueError, match="nonfinite.*thresholds"):
        p.fit_class_frequencies(
            p.ClassFrequencyPrior((1.0, 1.0)), np.array([-1e308, 1e308]), rng=rng
        )
    assert snapshot_generator(rng) == initial


def test_resource_caps_reject_without_advancing_rng() -> None:
    from r0.modules.priors.lib.raw_draw_records import RawDrawLimits

    rng = np.random.default_rng(3)
    initial = snapshot_generator(rng)
    prior = p.ClassFrequencyPrior((1.0, 1.0, 1.0))
    with pytest.raises(ValueError, match="limits"):
        p.fit_class_frequencies(prior, np.ones(8), rng=rng, limits=p.CausalLimits(parameters=1))
    assert snapshot_generator(rng) == initial
    with pytest.raises(ValueError, match="limit"):
        p.fit_class_frequencies(prior, np.ones(8), rng=rng, raw_limits=RawDrawLimits(draws=2))
    assert snapshot_generator(rng) == initial
