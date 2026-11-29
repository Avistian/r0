"""Independent draw arithmetic, preference dependence and strict compilation."""

import json
import math
from dataclasses import asdict, replace
from statistics import NormalDist
from typing import Any

import numpy as np
import pytest

from r0.modules import generation as g
from r0.modules import priors as p
from r0.modules.priors.lib.generator_snapshot import snapshot_generator


def template() -> str:
    return json.dumps(
        asdict(
            g.ObservationRequest(
                p.MissingnessPlan("mcar", (0,), probability=0.2),
                measurements=(
                    p.MeasurementStage("affine", (0,), (("scale", 1.0), ("shift", 0.0))),
                ),
                target_noise=p.TargetNoisePlan("gaussian", scale=1.0),
            )
        )
    )


def request(
    scalar: p.NetworkScalarPrior,
    *,
    paths: tuple[tuple[str | int, ...], ...] = (("plan", "probability"),),
) -> g.ObservationHyperprior:
    return g.ObservationHyperprior(
        (
            g.ObservationRegime(
                "example", template(), (g.ObservationParameterPrior("value", paths, scalar),)
            ),
        ),
        (1.0,),
    )


@pytest.mark.parametrize(
    "engine",
    [np.random.PCG64, np.random.PCG64DXSM, np.random.Philox, np.random.SFC64, np.random.MT19937],
)
@pytest.mark.parametrize("family", ["fixed", "uniform", "log-uniform", "choice"])
def test_scalar_draws_against_independent_oracle(engine: Any, family: str) -> None:
    prior = (
        p.NetworkScalarPrior(family, low=0.1, high=0.1 if family == "fixed" else 0.8)
        if family != "choice"
        else p.NetworkScalarPrior("choice", choices=(0.1, 0.3, 0.7))
    )
    specification = request(prior)
    rng = np.random.Generator(engine(42))
    observed, receipt = g.sample_observation_request(specification, rng=rng)
    oracle = np.random.Generator(engine(42))
    assert oracle.choice(1, p=(1.0,)) == 0
    if family == "fixed":
        expected = 0.1
    elif family == "choice":
        expected = (0.1, 0.3, 0.7)[int(oracle.integers(3))]
    else:
        q = float(oracle.random())
        expected = (
            0.1 + q * (0.8 - 0.1)
            if family == "uniform"
            else math.exp(math.log(0.1) + q * (math.log(0.8) - math.log(0.1)))
        )
    assert observed.plan.probability == expected
    assert receipt.final == snapshot_generator(oracle)
    assert snapshot_generator(rng) == receipt.final
    assert g.sampled_observation_from_json(receipt.to_json()) == receipt
    assert g.observation_request_from_sample(receipt) == observed


@pytest.mark.parametrize("family", ["p1-paper-tnlu-v1", "tabicl-9530bd6-tnlu-v1"])
@pytest.mark.parametrize(
    "engine",
    [np.random.PCG64, np.random.PCG64DXSM, np.random.Philox, np.random.SFC64, np.random.MT19937],
)
def test_shared_preference_is_one_law_with_distinct_conditional_draws(
    family: str, engine: Any
) -> None:
    scalar = p.NetworkScalarPrior(family, low=0.1, high=2.0)
    parameters = (
        g.ObservationParameterPrior(
            "feature-scale", (("measurements", 0, "parameters", 0, 1),), scalar, "scale-family"
        ),
        g.ObservationParameterPrior(
            "target-scale", (("target_noise", "scale"),), scalar, "scale-family"
        ),
    )
    prior = g.ObservationHyperprior(
        (g.ObservationRegime("shared", template(), parameters),), (1.0,)
    )
    observed, receipt = g.sample_observation_request(prior, rng=np.random.Generator(engine(31)))
    oracle = np.random.Generator(engine(31))
    oracle.choice(1, p=(1.0,))
    mu = math.exp(float(oracle.uniform(math.log(0.1), math.log(2))))
    sigma = (
        math.exp(float(oracle.uniform(math.log(0.1), math.log(2))))
        if family == "p1-paper-tnlu-v1"
        else mu * math.exp(float(oracle.uniform(math.log(0.01), 0.0)))
    )
    normal = NormalDist()
    lo = normal.cdf(-mu / sigma)
    expected = [
        mu + sigma * normal.inv_cdf(lo + float(oracle.random()) * (1 - lo)) for _ in range(2)
    ]
    assert receipt.values[0].law == receipt.values[1].law
    assert receipt.values[0].value != receipt.values[1].value
    assert [v.value for v in receipt.values] == expected
    assert observed.measurements[0].controls["scale"] == expected[0]
    assert isinstance(observed.target_noise, p.TargetNoisePlan)
    assert observed.target_noise.scale == expected[1]
    assert receipt.final == snapshot_generator(oracle)


def test_shared_value_broadcast_and_integer_controls() -> None:
    scalar = p.NetworkScalarPrior("uniform", low=0.1, high=0.8)
    observed, receipt = g.sample_observation_request(
        request(scalar, paths=(("plan", "probability"), ("target_noise", "scale"))),
        rng=np.random.default_rng(3),
    )
    assert isinstance(observed.target_noise, p.TargetNoisePlan)
    assert observed.plan.probability == observed.target_noise.scale
    assert len(receipt.values) == 1
    specification = request(
        p.NetworkScalarPrior("integer-uniform", low=0, high=1), paths=(("plan", "columns", 0),)
    )
    result = g.sample_observation_request(specification, rng=np.random.default_rng(4))[0]
    assert type(result.plan.columns[0]) is int
    assert result.plan.columns[0] in (0, 1)


def test_schema_failure_and_nonintegral_integer_roll_back_rng() -> None:
    for specification in (
        request(p.NetworkScalarPrior("uniform", low=1.1, high=2.0)),
        request(
            p.NetworkScalarPrior("uniform", low=0.1, high=0.9), paths=(("plan", "columns", 0),)
        ),
    ):
        rng = np.random.default_rng(11)
        before = snapshot_generator(rng)
        with pytest.raises(ValueError, match="missingness plan|exactly integral"):
            g.sample_observation_request(specification, rng=rng)
        assert snapshot_generator(rng) == before


def test_explicit_regime_probabilities_and_zero_mass_templates() -> None:
    first = g.ObservationRegime("mcar", template())
    other = json.loads(template())
    other["plan"]["mode"] = "column"
    second = g.ObservationRegime("column", json.dumps(other))
    prior = g.ObservationHyperprior((first, second), (0.0, 1.0))
    observed, receipt = g.sample_observation_request(prior, rng=np.random.default_rng(5))
    assert receipt.selected_index == 1
    assert observed.plan.mode == "column"
    # Even zero-probability templates must compile before drawing.
    invalid = json.loads(template())
    invalid["plan"]["probability"] = 2
    prior = replace(prior, regimes=(g.ObservationRegime("bad", json.dumps(invalid)), second))
    rng = np.random.default_rng(5)
    before = snapshot_generator(rng)
    with pytest.raises(ValueError, match="missingness plan"):
        g.sample_observation_request(prior, rng=rng)
    assert snapshot_generator(rng) == before


def test_tampered_sampling_receipt_and_duplicate_targets_rejected() -> None:
    prior = request(p.NetworkScalarPrior("uniform", low=0.1, high=0.8))
    receipt = g.sample_observation_request(prior, rng=np.random.default_rng(1))[1]
    for field in ("values", "selected_index", "realized_json", "raw", "final"):
        raw = json.loads(receipt.to_json())
        raw[field] = None
        with pytest.raises(ValueError, match="complete replay"):
            g.sampled_observation_from_json(json.dumps(raw))
    parameter = prior.regimes[0].parameters[0]
    with pytest.raises(ValueError, match="overlap"):
        replace(prior.regimes[0], parameters=(parameter, replace(parameter, key="other")))
    with pytest.raises(ValueError, match="identical scalar"):
        replace(
            prior.regimes[0],
            parameters=(
                replace(parameter, preference="shared"),
                replace(
                    parameter,
                    key="other",
                    paths=(("target_noise", "scale"),),
                    preference="shared",
                    prior=p.NetworkScalarPrior("fixed"),
                ),
            ),
        )


@pytest.mark.parametrize(
    "path",
    [
        ("seed",),
        ("seed", "x"),
        ("plan", "missing"),
        ("plan", "columns", -1),
        ("plan", "columns", True),
        ("plan", "mode"),
    ],
)
def test_invalid_parameter_paths(path: Any) -> None:
    with pytest.raises(ValueError, match="path|numeric control"):
        request(p.NetworkScalarPrior(), paths=(path,))


def test_valid_extreme_floating_controls_are_not_limited_by_integer_precision() -> None:
    raw = json.loads(template())
    raw["target_noise"]["scale"] = 1e100
    parameter = g.ObservationParameterPrior(
        "extreme",
        (("target_noise", "scale"),),
        p.NetworkScalarPrior("fixed", low=1e100, high=1e100),
    )
    specification = g.ObservationHyperprior(
        (g.ObservationRegime("extreme", json.dumps(raw), (parameter,)),), (1.0,)
    )
    observed, receipt = g.sample_observation_request(specification, rng=np.random.default_rng(3))
    assert isinstance(observed.target_noise, p.TargetNoisePlan)
    assert observed.target_noise.scale == 1e100
    assert g.sampled_observation_from_json(receipt.to_json()) == receipt
