"""Replayable Gamma-normalized mixture weights and exact finite proposal quotas."""

import hashlib
import json
import math
from dataclasses import asdict, dataclass, replace
from fractions import Fraction
from typing import Any, cast

import numpy as np

from r0.modules.generation.lib.correlated_mixture import (
    CorrelatedCoverageMixturePrior,
    correlated_prior_from_dict,
    sample_correlated_mixture,
)
from r0.modules.generation.lib.coverage import CoveragePlan, coverage_plan_from_json
from r0.modules.priors import RawDrawLedger, RawDrawLimits, RawDrawRecord
from r0.modules.priors.lib.generator_snapshot import GeneratorSnapshot, snapshot_generator

_MAX_DOCUMENT = 32 * 1024**2
_RAW_LIMITS = RawDrawLimits(draws=1, numbers=4096, working_bytes=8 * 1024**2)


@dataclass(frozen=True, slots=True)
class CoverageMixturePrior:
    template: CoveragePlan
    concentrations: tuple[tuple[str, float], ...]
    version: str = "dirichlet-coverage-mixture-r0-v1"

    def __post_init__(self) -> None:
        if (
            type(self.template) is not CoveragePlan
            or self.version != "dirichlet-coverage-mixture-r0-v1"
        ):
            raise ValueError("mixture prior requires a coverage template and known version")
        if self.template.hierarchy is not None:
            raise ValueError("flat mixture prior cannot replace hierarchical branch weights")
        if type(self.concentrations) is not tuple or len(self.concentrations) != len(
            self.template.strata
        ):
            raise ValueError("mixture concentrations must name every stratum exactly once")
        if any(
            type(pair) is not tuple
            or len(pair) != 2
            or type(pair[0]) is not str
            or type(pair[1]) not in (int, float)
            or not math.isfinite(pair[1])
            or pair[1] < 0
            for pair in self.concentrations
        ):
            raise ValueError("mixture concentrations must be finite nonnegative numbers")
        if len({key for key, _ in self.concentrations}) != len(self.concentrations) or {
            key for key, _ in self.concentrations
        } != {s.key for s in self.template.strata}:
            raise ValueError("mixture concentrations must name every stratum exactly once")
        if not any(alpha > 0 for _, alpha in self.concentrations):
            raise ValueError("mixture concentration must include a positive residual component")

    def to_dict(self) -> dict[str, Any]:
        return {
            "template": json.loads(self.template.to_json()),
            "concentrations": sorted(self.concentrations),
            "version": self.version,
        }


@dataclass(frozen=True, slots=True)
class SampledCoverageMixture:
    prior: CoverageMixturePrior | CorrelatedCoverageMixturePrior
    masses: tuple[float, ...]
    probabilities: tuple[float, ...]
    counts: tuple[tuple[str, int], ...]
    initial: GeneratorSnapshot
    final: GeneratorSnapshot
    raw: tuple[RawDrawRecord, ...]
    plan: CoveragePlan
    version: str = "sampled-coverage-mixture-v1"

    def to_json(self) -> str:
        return json.dumps(
            {
                "prior": self.prior.to_dict(),
                "masses": self.masses,
                "probabilities": self.probabilities,
                "counts": self.counts,
                "initial": asdict(self.initial),
                "final": asdict(self.final),
                "raw": [asdict(draw) for draw in self.raw],
                "plan": json.loads(self.plan.to_json()),
                "version": self.version,
            },
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )

    @property
    def identity(self) -> str:
        return hashlib.sha256(self.to_json().encode()).hexdigest()


def sample_coverage_mixture(
    prior: CoverageMixturePrior | CorrelatedCoverageMixturePrior, *, rng: np.random.Generator
) -> SampledCoverageMixture:
    """Draw once, reserve minimums, then apportion residual quota without retries.

    Concentrations replace the template's fixed weights. Zero concentration is
    an explicit excluded residual component; its minimum quota remains reserved.
    A numerically undefined Gamma/normalization draw fails atomically.
    """
    if type(prior) is CorrelatedCoverageMixturePrior:
        return sample_correlated_mixture(prior, rng=rng)
    if type(prior) is not CoverageMixturePrior:
        raise ValueError("mixture sampling requires a frozen prior")
    ordered = sorted(prior.template.strata, key=lambda s: s.key)
    alphas = dict(prior.concentrations)
    positive = [s.key for s in ordered if alphas[s.key] > 0]
    capture = RawDrawLedger(limits=_RAW_LIMITS)
    with capture.transaction(rng) as (staged, ledger):
        initial = snapshot_generator(staged)
        sampled = ledger.draw(
            staged,
            owner=("coverage-mixture",),
            role="component-masses",
            distribution="gamma_vector",
            shape=(len(positive),),
            parameters=(("concentrations", tuple(alphas[k] for k in positive)),),
        )
        if not np.isfinite(sampled).all() or np.any(sampled <= 0):
            raise ValueError("undefined Dirichlet mass; no clipping or retry")
        by_key = dict(zip(positive, map(float, sampled), strict=True))
        masses = tuple(by_key.get(s.key, 0.0) for s in ordered)
        scaled = np.asarray(masses) / max(masses)
        probabilities = scaled / scaled.sum()
        if any(probabilities[i] <= 0 for i, s in enumerate(ordered) if alphas[s.key] > 0):
            raise ValueError("Dirichlet normalization underflow; no repair")
        # Fractions preserve each finite binary64 Gamma mass exactly. Do not
        # quantize weights to an arbitrary integer grid before apportionment.
        counts, plan = allocate_masses(prior.template, masses)
        result = SampledCoverageMixture(
            prior,
            masses,
            tuple(map(float, probabilities)),
            counts,
            initial,
            snapshot_generator(staged),
            ledger.freeze(),
            plan,
        )
        if len(result.to_json().encode()) > _MAX_DOCUMENT:
            raise ValueError("sampled mixture receipt exceeds 32 MiB")
    return result


def allocate_masses(template: CoveragePlan, masses: tuple[float, ...]):
    """Allocate already validated canonical masses using exact binary64 fractions."""
    ordered = sorted(template.strata, key=lambda s: s.key)
    rational = [Fraction(mass) for mass in masses]
    residual = template.total - sum(s.minimum for s in ordered)
    total_mass = sum(rational)
    quotas = [residual * mass / total_mass for mass in rational]
    counts = [s.minimum + int(q) for s, q in zip(ordered, quotas, strict=True)]
    remainder = template.total - sum(counts)
    for i in sorted(
        range(len(ordered)), key=lambda i: (-(quotas[i] - int(quotas[i])), ordered[i].key)
    )[:remainder]:
        counts[i] += 1
    plan = replace(
        template,
        strata=tuple(replace(s, minimum=n, weight=0) for s, n in zip(ordered, counts, strict=True)),
    )
    return tuple((s.key, n) for s, n in zip(ordered, counts, strict=True)), plan


def _object(value: Any, keys: set[str]) -> dict[str, Any]:
    if type(value) is not dict or set(cast(dict[str, Any], value)) != keys:
        raise ValueError("sampled mixture document fields differ")
    return cast(dict[str, Any], value)


def sampled_mixture_from_json(document: str) -> SampledCoverageMixture:
    if type(document) is not str or len(document.encode()) > _MAX_DOCUMENT:
        raise ValueError("sampled mixture requires bounded JSON")
    raw = _object(
        json.loads(document),
        {
            "prior",
            "masses",
            "probabilities",
            "counts",
            "initial",
            "final",
            "raw",
            "plan",
            "version",
        },
    )
    if raw["version"] != "sampled-coverage-mixture-v1":
        raise ValueError("unknown sampled mixture version")
    prior: CoverageMixturePrior | CorrelatedCoverageMixturePrior
    if (
        type(raw["prior"]) is dict
        and cast(dict[str, Any], raw["prior"]).get("version")
        == "correlated-logistic-normal-coverage-mixture-r0-v1"
    ):
        prior = correlated_prior_from_dict(raw["prior"])
    else:
        request = _object(raw["prior"], {"template", "concentrations", "version"})
        concentrations = request["concentrations"]
        if (
            type(concentrations) is not list
            or not 1 <= len(cast(list[Any], concentrations)) <= 4096
            or any(
                type(item) is not list or len(item) != 2 for item in cast(list[Any], concentrations)
            )
        ):
            raise ValueError("mixture concentrations must be bounded key/value arrays")
        prior = CoverageMixturePrior(
            coverage_plan_from_json(json.dumps(request["template"])),
            tuple((item[0], item[1]) for item in cast(list[Any], concentrations)),
            request["version"],
        )
    initial = GeneratorSnapshot(
        **_object(raw["initial"], {"engine", "payload", "digest", "numpy_version", "version"})
    )
    result = sample_coverage_mixture(prior, rng=initial.restore())
    if result.to_json() != json.dumps(raw, sort_keys=True, separators=(",", ":"), allow_nan=False):
        raise ValueError("sampled mixture differs from complete replay")
    return result
