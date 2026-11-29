"""Independent Gamma draws and exact rational quotas for outer mixture sampling."""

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
    plan = g.CoveragePlan(
        tuple(g.CoverageStratum(key, request, minimum=1) for key in ("a", "b", "rare")),
        total,
        shard_size=3,
    )
    return g.CoverageMixturePrior(plan, (("b", 4.0), ("rare", 0.0), ("a", 0.5)))


@pytest.mark.parametrize(
    "engine",
    [np.random.PCG64, np.random.PCG64DXSM, np.random.Philox, np.random.SFC64, np.random.MT19937],
)
def test_gamma_oracle_and_exact_floor_allocation(engine: Any) -> None:
    request = prior()
    rng = np.random.Generator(engine(91))
    result = g.sample_coverage_mixture(request, rng=rng)
    oracle = np.random.Generator(engine(91))
    masses = oracle.gamma((0.5, 4.0), size=(2,))
    np.testing.assert_array_equal(result.masses, (*masses, 0.0))
    shares = [Fraction(float(x)) / sum(Fraction(float(y)) for y in masses) for x in masses]
    ideal = [20 * q for q in shares]
    expected = [1 + int(q) for q in ideal]
    if sum(expected) < 22:
        winner = max(range(2), key=lambda i: (ideal[i] - int(ideal[i]), -i))
        expected[winner] += 1
    assert [a.count for a in g.coverage_allocations(result.plan)] == [*expected, 1]
    assert result.final == snapshot_generator(oracle)
    assert g.sampled_mixture_from_json(result.to_json()).to_json() == result.to_json()
    assert (
        g.sample_coverage_mixture(
            replace(request, concentrations=tuple(reversed(request.concentrations))),
            rng=np.random.Generator(engine(91)),
        ).to_json()
        == result.to_json()
    )


def test_receipt_tampering_and_rng_rollback(monkeypatch: pytest.MonkeyPatch) -> None:
    from r0.modules.generation.lib import mixture_sampling as module

    request = prior()
    rng = np.random.default_rng(2)
    result = g.sample_coverage_mixture(request, rng=rng)
    for field in ("probabilities", "masses", "raw", "counts"):
        raw = json.loads(result.to_json())
        raw[field] = []
        with pytest.raises(ValueError, match="replay"):
            g.sampled_mixture_from_json(json.dumps(raw))
    before = snapshot_generator(rng)

    real_draw = module.RawDrawLedger.draw

    def invalid(*args: Any, **kwargs: Any):
        return np.zeros_like(real_draw(*args, **kwargs))

    monkeypatch.setattr(module.RawDrawLedger, "draw", invalid)
    with pytest.raises(ValueError, match="mass"):
        g.sample_coverage_mixture(request, rng=rng)
    assert snapshot_generator(rng) == before


def test_prior_validation_and_100m_exact_total() -> None:
    request = prior(100_000_000)
    result = g.sample_coverage_mixture(request, rng=np.random.default_rng(3))
    assert sum(a.count for a in g.coverage_allocations(result.plan)) == 100_000_000
    assert len(result.to_json()) < 30000
    for values in (
        (("a", 1.0),),
        (("a", 0.0), ("b", 0.0), ("rare", 0.0)),
        (("a", float("nan")), ("b", 1.0), ("rare", 1.0)),
    ):
        with pytest.raises(ValueError, match="concentration"):
            replace(request, concentrations=values)


def test_saved_mixture_resume_binds_full_sampling_receipt(tmp_path: Path) -> None:
    result = g.sample_coverage_mixture(prior(3), rng=np.random.default_rng(7))
    assert g.run_mixture_shard(result, 0, tmp_path).returncode == 0
    report = g.inspect_mixture(result, tmp_path)
    assert report["coverage"]["totals"]["committed"] == 1
    resumed = g.run_mixture_shard(g.sampled_mixture_from_json(result.to_json()), 0, tmp_path)
    assert resumed.summary is not None
    assert resumed.summary["generated"] == 0
    # All quota is reserved in this fixture, so different random draws give the
    # same realized plan. The root still must reject different sampling custody.
    other = g.sample_coverage_mixture(prior(3), rng=np.random.default_rng(8))
    assert other.plan.identity == result.plan.identity
    with pytest.raises(ValueError, match="different mixture"):
        g.run_mixture_shard(other, 0, tmp_path)
    # JSON numeric equality must not let a boolean replace an integer quota in
    # the persisted receipt while the inspector reports the original identity.
    receipt = tmp_path / "mixture-sampling.json"
    altered = json.loads(receipt.read_text())
    altered["counts"][0][1] = True
    receipt.write_text(json.dumps(altered))
    with pytest.raises(ValueError, match="different mixture"):
        g.inspect_mixture(result, tmp_path)
