"""Fixed-seed large samples of Beta network scalar laws against authored contracts.

Each `docs/contracts/laws/network-beta-*.json` file states the closed-form or numerically
inverted law of `NetworkScalarValue.unrounded` (the affine Beta draw before rounding and
offset). Tolerances are five sampling standard errors, or the asymptotic KS critical value.
"""

import json
import math
from collections.abc import Callable
from functools import cache
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

from r0.modules import priors as p

Floats = NDArray[np.float64]

ROOT = Path(__file__).resolve().parents[2]
CONTRACTS = sorted((ROOT / "docs/contracts/laws").glob("network-beta-*.json"))
Z = 5
KS_ALPHA = 0.001
KS_COEFFICIENT = 1.94947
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


def _continued_fraction(x: Floats, a: float, b: float) -> Floats:
    """I_x(a,b) = x^a (1-x)^b / (a B(a,b)) / (1 + d1/(1 + d2/(1 + ...))), DLMF 8.17.22.

    Evaluated by the modified Lentz method; converges quickly for x < (a+1)/(a+b+2).
    """
    tiny = 1e-300
    f, c, d = np.ones_like(x), np.ones_like(x), np.zeros_like(x)
    for j in range(1, 1000):
        m = j // 2
        if j % 2:
            dj = -(a + m) * (a + b + m) * x / ((a + 2 * m) * (a + 2 * m + 1))
        else:
            dj = m * (b - m) * x / ((a + 2 * m - 1) * (a + 2 * m))
        d = 1 + dj * d
        d = 1 / np.where(np.abs(d) < tiny, tiny, d)
        c = 1 + dj / c
        c = np.where(np.abs(c) < tiny, tiny, c)
        delta = c * d
        f = f * delta
        if np.all(np.abs(delta - 1) < 1e-15):
            break
    else:
        raise AssertionError("incomplete beta continued fraction did not converge")
    log_beta = math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)
    return np.exp(a * np.log(x) + b * np.log1p(-x) - math.log(a) - log_beta) / f


def beta_cdf(x: Floats, a: float, b: float) -> Floats:
    """Regularized incomplete beta I_x(a,b), using I_x(a,b) = 1 - I_{1-x}(b,a) above the mode."""
    x = np.asarray(x, dtype=np.float64)
    out = np.where(x >= 1, 1.0, 0.0)
    inner = (x > 0) & (x < 1)
    direct = inner & (x < (a + 1) / (a + b + 2))
    swapped = inner & ~direct
    out[direct] = _continued_fraction(x[direct], a, b)
    out[swapped] = 1 - _continued_fraction(1 - x[swapped], b, a)
    return out


def beta_ppf(q: float, a: float, b: float) -> float:
    """Inverse of `beta_cdf` by bisection to adjacent doubles."""
    low, high = 0.0, 1.0
    while True:
        mid = (low + high) / 2
        if mid in (low, high):
            return mid
        if beta_cdf(np.array([mid]), a, b)[0] < q:
            low = mid
        else:
            high = mid


def beta_pdf(x: float, a: float, b: float) -> float:
    log_beta = math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)
    return math.exp((a - 1) * math.log(x) + (b - 1) * math.log1p(-x) - log_beta)


def kolmogorov_survival(c: float) -> float:
    """Asymptotic P(sqrt(n) D_n > c) = 2 sum_k (-1)^(k-1) exp(-2 k^2 c^2)."""
    return 2 * sum((-1) ** (k - 1) * math.exp(-2 * k * k * c * c) for k in range(1, 101))


def unit_moments(a: float, b: float) -> tuple[float, float, float]:
    """Mean, variance and fourth central moment of Beta(a,b) from raw moments."""
    raw = [math.prod((a + r) / (a + b + r) for r in range(k)) for k in range(5)]
    mean = raw[1]
    variance = raw[2] - mean**2
    mu4 = raw[4] - 4 * mean * raw[3] + 6 * mean**2 * raw[2] - 3 * mean**4
    return mean, variance, mu4


def load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


@cache
def draw(path: Path) -> tuple[Floats, Floats]:
    contract = load(path)
    prior = p.NetworkBetaPrior(**contract["prior"])
    rng = np.random.Generator(np.random.PCG64(contract["seed"]))
    values = [p.sample_network_scalar(prior, rng, role="contract") for _ in range(contract["n"])]
    assert all(v.quantile is None for v in values)
    return (
        np.array([v.unrounded for v in values], dtype=np.float64),
        np.array([v.value for v in values], dtype=np.float64),
    )


def check_contract(path: Path) -> dict[str, Any]:
    """Compare one contract's fixed-seed sample to its stated law; returns every number used.

    The quantile tolerance is 5 * sqrt(q(1-q)/n) / f(x_q), where f is the closed-form
    density of the affine draw, Beta(a,b) density at (x_q-low)/(high-low) over (high-low).
    """
    contract = load(path)
    prior, n = contract["prior"], int(contract["n"])
    a, b, low, high, offset = (float(prior[k]) for k in ("alpha", "beta", "low", "high", "offset"))
    unrounded, value = draw(path)
    mean, variance = (contract["moments"][k]["value"] for k in ("mean", "variance"))
    mu4 = contract["moments"]["mu4"]["value"]
    checks: dict[str, dict[str, Any]] = {}

    tolerance = Z * math.sqrt(variance / n)
    observed = float(unrounded.mean())
    checks["mean"] = dict(
        observed=observed,
        expected=mean,
        tolerance=tolerance,
        passed=abs(observed - mean) <= tolerance,
    )
    tolerance = Z * math.sqrt(mu4 / n - variance**2 * (n - 3) / (n * (n - 1)))
    observed = float(unrounded.var(ddof=1))
    checks["variance"] = dict(
        observed=observed,
        expected=variance,
        tolerance=tolerance,
        passed=abs(observed - variance) <= tolerance,
    )
    bounds = contract["range"]
    checks["range"] = dict(
        observed_min=float(unrounded.min()),
        observed_max=float(unrounded.max()),
        passed=bool(bounds["low"] <= unrounded.min() and unrounded.max() <= bounds["high"]),
    )
    for key, quantile in contract.get("quantiles", {}).items():
        q, expected = float(key), quantile["value"]
        density = beta_pdf((expected - low) / (high - low), a, b) / (high - low)
        tolerance = Z * math.sqrt(q * (1 - q) / n) / density
        observed = float(np.quantile(unrounded, q))
        checks[f"quantile:{key}"] = dict(
            observed=observed,
            expected=expected,
            density=density,
            tolerance=tolerance,
            passed=abs(observed - expected) <= tolerance,
        )
    cdf = beta_cdf((np.sort(unrounded) - low) / (high - low), a, b)
    ranks = np.arange(1, n + 1, dtype=np.float64)
    statistic = max(float((ranks / n - cdf).max()), float((cdf - (ranks - 1) / n).max()))
    critical = KS_COEFFICIENT / math.sqrt(n)
    checks["ks"] = dict(statistic=statistic, critical_value=critical, passed=statistic <= critical)
    if prior["rounded"]:
        mapped = np.array([float(round(float(x))) for x in unrounded], dtype=np.float64) + offset
        support = value - offset
        on_support: NDArray[np.bool_] = (
            (support == np.round(support)) & (round(low) <= support) & (support <= round(high))
        )
        checks["rounding"] = dict(
            mismatches=int((value != mapped).sum()),
            off_support=int((~on_support).sum()),
            passed=bool((value == mapped).all() and on_support.all()),
        )
    else:
        checks["offset"] = dict(
            mismatches=int((value != unrounded + offset).sum()),
            passed=bool((value == unrounded + offset).all()),
        )
    passed = all(check["passed"] for check in checks.values())
    return dict(id=contract["id"], status="PASS" if passed else "FAIL", checks=checks)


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
