"""Fixed-seed large samples of Beta network scalar laws against authored contracts.

The checker lives in `beta_law_contracts.py` so the verification summary script runs the
same code; these tests also check the contracts' own numbers and the checker's helpers.
"""

import json
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
from beta_law_contracts import (
    CONTRACTS,
    KS_ALPHA,
    KS_COEFFICIENT,
    Floats,
    beta_cdf,
    beta_ppf,
    check_contract,
    kolmogorov_survival,
    load,
    unit_moments,
)

TOLERANCES = {
    "mean": "5 * sqrt(variance / n)",
    "variance": "5 * sqrt(mu4/n - variance^2 * (n-3)/(n*(n-1)))",
    "quantiles": "5 * sqrt(p * (1-p) / n) / f_hat",
}
CLOSED_FORMS: dict[tuple[float, float], Callable[[Floats], Floats]] = {
    (1.0, 1.0): lambda x: x,
    (1.0, 2.0): lambda x: 1 - (1 - x) ** 2,
    (2.0, 1.0): lambda x: x**2,
    (2.0, 2.0): lambda x: 3 * x**2 - 2 * x**3,
}

GRID = np.linspace(0.0, 1.0, 257)


@pytest.mark.parametrize(("a", "b"), sorted(CLOSED_FORMS))
def test_incomplete_beta_helper_matches_closed_forms(a: float, b: float):
    expected = CLOSED_FORMS[a, b](GRID)
    np.testing.assert_allclose(beta_cdf(GRID, a, b), expected, rtol=0, atol=1e-12)
    for q in GRID[16:-1:16]:
        assert beta_cdf(np.array([beta_ppf(q, a, b)]), a, b)[0] == pytest.approx(q, abs=1e-12)


def test_ks_critical_value_is_the_asymptotic_level():
    assert kolmogorov_survival(KS_COEFFICIENT) == pytest.approx(KS_ALPHA, abs=1e-6)


def test_contract_set_is_present():
    assert [path.stem for path in CONTRACTS] == [
        "network-beta-1-1-unit",
        "network-beta-1-2-unit",
        "network-beta-2-1-unit",
        "network-beta-2-2-unit",
        "network-beta-depth-example",
        "network-beta-weight-unrounded",
        "network-beta-width-example",
    ]


@pytest.mark.parametrize("path", CONTRACTS, ids=lambda path: path.stem)
def test_contract_numbers_follow_their_sources(path: Path):
    contract = load(path)
    prior = contract["prior"]
    a, b, low, high = prior["alpha"], prior["beta"], prior["low"], prior["high"]
    assert contract["id"] == path.stem
    assert contract["law"] == prior["version"] == "network-beta-prior-v1"
    assert (contract["observe"], contract["n"], contract["seed"], contract["engine"]) == (
        "unrounded",
        20000,
        20261202,
        "PCG64",
    )
    for key, text in TOLERANCES.items():
        assert contract["tests"][key]["tolerance"] == text
    assert contract["tests"]["ks"]["alpha"] == KS_ALPHA
    assert contract["tests"]["ks"]["critical_value"] == f"{KS_COEFFICIENT} / sqrt(n)"

    mean, variance, mu4 = unit_moments(a, b)
    width = high - low
    moments = contract["moments"]
    assert moments["mean"]["value"] == pytest.approx(low + width * mean, rel=1e-12)
    assert moments["variance"]["value"] == pytest.approx(width**2 * variance, rel=1e-12)
    assert moments["mu4"]["value"] == pytest.approx(width**4 * mu4, rel=1e-12)
    assert (contract["range"]["low"], contract["range"]["high"]) == (low, high)
    assert all(m["source"].startswith("closed form: ") for m in moments.values())

    quantiles = contract.get("quantiles", {})
    if (a, b) in CLOSED_FORMS:
        assert quantiles, "closed-form contracts state quantiles"
    for key, quantile in quantiles.items():
        expected = low + width * beta_ppf(float(key), a, b)
        assert quantile["value"] == pytest.approx(expected, abs=1e-10 * width)
        assert quantile["source"].startswith(
            "closed form: " if (a, b) in CLOSED_FORMS else "numerical inverse "
        )


@pytest.mark.parametrize("path", CONTRACTS, ids=lambda path: path.stem)
def test_large_sample_matches_contract(path: Path):
    result = check_contract(path)
    failed = {name: check for name, check in result["checks"].items() if not check["passed"]}
    assert result["status"] == "PASS", json.dumps(failed, indent=2)
