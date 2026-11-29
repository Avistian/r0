"""Source batch quantiles match sklearn and retain inclusive bucket replay."""

import json
from dataclasses import asdict, replace
from typing import Any

import numpy as np
import pytest
from sklearn.preprocessing import QuantileTransformer  # pyright: ignore[reportMissingTypeStubs]

from r0.modules import priors as p


@pytest.mark.parametrize("kind", ["continuous", "ties", "constant", "singleton"])
def test_batch_quantiles_match_independent_backend(kind: str) -> None:
    values = np.random.default_rng(44).normal(size=1234)
    if kind == "ties":
        values = np.round(values)
    elif kind == "constant":
        values[:] = 7.0
    elif kind == "singleton":
        values = values[:1]
    rng = np.random.default_rng(7)
    expected_rng = np.random.default_rng(7)
    fitted = p.fit_batch_quantile_buckets(values, classes=8, rng=rng)
    backend: Any = QuantileTransformer(n_quantiles=min(1000, len(values)))
    expected_uniform = backend.fit_transform(values[:, None])[:, 0]
    cuts = np.r_[np.sort(expected_rng.uniform(size=7)), 1.0]
    # Independent literal first-upper-bound definition, not searchsorted.
    expected_labels = np.argmax(expected_uniform[:, None] <= cuts, axis=1)
    np.testing.assert_array_equal(fitted.uniform(values), expected_uniform)
    np.testing.assert_array_equal(fitted.apply(values), expected_labels)
    np.testing.assert_array_equal(rng.random(16), expected_rng.random(16))
    fresh = np.array([-100.0, -2.0, 0.0, 7.0, 100.0])
    np.testing.assert_array_equal(fitted.uniform(fresh), backend.transform(fresh[:, None])[:, 0])
    reopened = p.batch_quantile_buckets_from_dict(json.loads(json.dumps(asdict(fitted))))
    assert reopened == fitted
    np.testing.assert_array_equal(reopened.apply(values), expected_labels)


def test_exact_cut_and_frozen_batch_replay(monkeypatch: pytest.MonkeyPatch) -> None:
    fitted = p.fit_batch_quantile_buckets(
        np.array([0.0, 1.0]), classes=2, rng=np.random.default_rng(73)
    )
    cut = fitted.cuts[0]
    # Two endpoint knots implement identity on [0,1], exposing exact cut ownership.
    probe = np.array([cut, np.nextafter(cut, 1.0), 0.0, 1.0])

    def forbidden(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("saved map must not refit")

    monkeypatch.setattr(QuantileTransformer, "fit", forbidden)
    np.testing.assert_array_equal(fitted.apply(probe), [0, 1, 0, 1])
    with pytest.raises(ValueError, match="RNG replay"):
        replace(fitted, cuts=(cut / 2, 1.0))
    with pytest.raises(ValueError, match="whole-batch"):
        replace(fitted, lifecycle="context-fit-v1")


def test_bad_input_preserves_caller_rng() -> None:
    rng = np.random.default_rng(9)
    state = json.dumps(rng.bit_generator.state)
    for values, classes in [(np.array([np.nan]), 3), (np.array([1.0]), True)]:
        with pytest.raises(ValueError, match="require"):
            p.fit_batch_quantile_buckets(values, classes=classes, rng=rng)
        assert json.dumps(rng.bit_generator.state) == state


def test_whole_batch_is_explicitly_different_from_context_fit() -> None:
    context = np.array([0.0, 1.0, 2.0])
    whole = np.r_[context, [10.0, 20.0, 30.0]]
    batch = p.fit_batch_quantile_buckets(whole, classes=4, rng=np.random.default_rng(1))
    context_only = p.fit_batch_quantile_buckets(context, classes=4, rng=np.random.default_rng(1))
    assert batch.lifecycle == "whole-batch-fit-v1"
    assert batch.calibration_sha256 != context_only.calibration_sha256
    assert not np.array_equal(batch.uniform(context), context_only.uniform(context))


@pytest.mark.parametrize("engine", [np.random.PCG64, np.random.MT19937, np.random.Philox])
def test_generator_engines_and_backend_failure_are_atomic(
    engine: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    rng = np.random.Generator(engine(70))
    expected = np.random.Generator(engine(70))
    values = np.array([1.0, 2.0, 2.0, 9.0])
    fitted = p.fit_batch_quantile_buckets(values, classes=3, rng=rng)
    np.testing.assert_array_equal(fitted.cuts, np.r_[np.sort(expected.uniform(size=2)), 1.0])
    reopened = p.batch_quantile_buckets_from_dict(json.loads(json.dumps(asdict(fitted))))
    assert reopened == fitted

    def failed_backend(*args: Any, **kwargs: Any) -> None:
        raise RuntimeError("deliberate fitting failure")

    monkeypatch.setattr(QuantileTransformer, "fit", failed_backend)
    with pytest.raises(RuntimeError, match="deliberate fitting failure"):
        p.fit_batch_quantile_buckets(values, classes=3, rng=rng)
    np.testing.assert_array_equal(rng.random(16), expected.random(16))
