"""Literal shared-factor oracle and saved custody for correlated outer preferences."""

import json
from dataclasses import replace
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from r0.modules import generation as g
from r0.modules import priors as p
from r0.modules.priors.lib.generator_snapshot import snapshot_generator


def prior(total: int = 23):
    request = g.RunRequest(
        p.LinearRecipe(rows=16, context_rows=8, features=1, signal_features=1, active_features=1),
        seed=57,
        count=1,
        group_size=1,
        max_seconds=30,
        max_bytes=8_000_000,
        sampling=g.RecipeSampling("polynomial"),
    )
    template = g.CoveragePlan(
        tuple(g.CoverageStratum(k, request, minimum=1) for k in ("a", "b", "rare")),
        total,
        shard_size=3,
    )
    return g.CorrelatedCoverageMixturePrior(
        template, (("b", -0.5, (-1.0, 0.0)), ("a", 0.5, (1.0, 0.0)))
    )


@pytest.mark.parametrize(
    "engine",
    [np.random.PCG64, np.random.PCG64DXSM, np.random.Philox, np.random.SFC64, np.random.MT19937],
)
def test_literal_factor_draw_and_exact_counts(engine: Any) -> None:
    request = prior()
    rng = np.random.Generator(engine(91))
    result = g.sample_coverage_mixture(request, rng=rng)
    oracle = np.random.Generator(engine(91))
    z = oracle.normal(size=(2,))
    logits = np.array([0.5 + z[0], -0.5 - z[0]])
    masses = np.exp(logits - logits.max())
    np.testing.assert_array_equal(result.masses, (*masses, 0.0))
    assert result.final == snapshot_generator(oracle)
    shares = [Fraction(float(v)) for v in masses]
    quotas = [20 * v / sum(shares) for v in shares]
    counts = [1 + int(v) for v in quotas]
    for i in sorted(range(2), key=lambda i: (-(quotas[i] - int(quotas[i])), i))[: 22 - sum(counts)]:
        counts[i] += 1
    assert result.counts == (("a", counts[0]), ("b", counts[1]), ("rare", 1))
    assert g.sampled_mixture_from_json(result.to_json()).to_json() == result.to_json()
    assert (
        g.sample_coverage_mixture(
            replace(request, components=tuple(reversed(request.components))),
            rng=np.random.Generator(engine(91)),
        ).identity
        == result.identity
    )


def test_degenerate_and_underflow_atomicity() -> None:
    request = prior(100_000_000)
    fixed = replace(request, components=(("a", 0.0, (0.0,)), ("b", 0.0, (0.0,))))
    result = g.sample_coverage_mixture(fixed, rng=np.random.default_rng(1))
    assert result.probabilities == (0.5, 0.5, 0.0)
    assert sum(n for _, n in result.counts) == 100_000_000
    rng = np.random.default_rng(1)
    before = snapshot_generator(rng)
    extreme = replace(request, components=(("a", 1000.0, (0.0,)), ("b", -1000.0, (0.0,))))
    with pytest.raises(ValueError, match="underflow"):
        g.sample_coverage_mixture(extreme, rng=rng)
    assert snapshot_generator(rng) == before


@pytest.mark.parametrize(
    "components",
    [
        (),
        (("bad", 0.0, (1.0,)),),
        (("a", True, (1.0,)),),
        (("a", 0.0, ()),),
        (("a", 0.0, (1.0,)), ("b", 0.0, (1.0, 2.0))),
        (("a", 0.0, (float("nan"),)),),
    ],
)
def test_invalid_factor_controls(components: Any) -> None:
    with pytest.raises(ValueError, match="component|factor"):
        replace(prior(), components=components)


def test_saved_run_and_tampered_factors(tmp_path: Path) -> None:
    result = g.sample_coverage_mixture(prior(3), rng=np.random.default_rng(7))
    assert g.run_mixture_shard(result, 0, tmp_path).returncode == 0
    again = g.run_mixture_shard(g.sampled_mixture_from_json(result.to_json()), 0, tmp_path)
    assert again.summary is not None
    assert again.summary["generated"] == 0
    assert g.inspect_mixture(result, tmp_path)["coverage"]["totals"]["committed"] == 1
    raw = json.loads(result.to_json())
    raw["prior"]["components"][0][2][0] = -1.0
    with pytest.raises(ValueError, match="replay"):
        g.sampled_mixture_from_json(json.dumps(raw))


def test_common_and_independent_factors() -> None:
    request = replace(prior(), components=(("a", 0.0, (1.0,)), ("b", 0.0, (1.0,))))
    same = g.sample_coverage_mixture(request, rng=np.random.default_rng(35))
    assert same.probabilities == (0.5, 0.5, 0.0)
    request = replace(request, components=(("a", 0.0, (1.0, 0.0)), ("b", 0.0, (0.0, 1.0))))
    result = g.sample_coverage_mixture(request, rng=np.random.default_rng(35))
    z = np.random.default_rng(35).normal(size=2)
    expected = np.exp(z - z.max())
    np.testing.assert_array_equal(result.masses, (*expected, 0.0))
