"""Shared Gaussian factors for correlated campaign-level logistic-normal weights."""

import json
import math
from dataclasses import dataclass
from typing import Any, cast

import numpy as np

from r0.modules.generation.lib.coverage import CoveragePlan, coverage_plan_from_json
from r0.modules.priors import RawDrawLedger, RawDrawLimits
from r0.modules.priors.lib.generator_snapshot import snapshot_generator

_VERSION = "correlated-logistic-normal-coverage-mixture-r0-v1"


@dataclass(frozen=True, slots=True)
class CorrelatedCoverageMixturePrior:
    template: CoveragePlan
    components: tuple[tuple[str, float, tuple[float, ...]], ...]
    version: str = _VERSION

    def __post_init__(self) -> None:
        if type(self.template) is not CoveragePlan or self.version != _VERSION:
            raise ValueError("correlated mixture requires a template and known version")
        if self.template.hierarchy is not None:
            raise ValueError("flat correlated mixture cannot replace hierarchical weights")
        if type(self.components) is not tuple or not 1 <= len(self.components) <= 4096:
            raise ValueError("correlated mixture requires bounded active components")
        keys: set[str] = set()
        widths: set[int] = set()
        for entry in self.components:
            if type(entry) is not tuple or len(entry) != 3:
                raise ValueError("component requires key, location and factor loadings")
            key, location, loadings = entry
            if type(key) is not str or key in keys:
                raise ValueError("component keys must be unique strings")
            if type(loadings) is not tuple or not 1 <= len(loadings) <= 64:
                raise ValueError("component requires 1 to 64 factor loadings")
            if any(
                type(v) not in (float, int) or not math.isfinite(v) for v in (location, *loadings)
            ):
                raise ValueError("component locations and loadings must be finite numbers")
            keys.add(key)
            widths.add(len(loadings))
        if len(widths) != 1 or not keys <= {s.key for s in self.template.strata}:
            raise ValueError("factor widths must match and keys must name template strata")

    def to_dict(self) -> dict[str, Any]:
        return {
            "template": json.loads(self.template.to_json()),
            "components": sorted(self.components),
            "version": self.version,
        }


def correlated_prior_from_dict(raw: Any) -> CorrelatedCoverageMixturePrior:
    if type(raw) is not dict or set(cast(dict[str, Any], raw)) != {
        "template",
        "components",
        "version",
    }:
        raise ValueError("correlated mixture prior fields differ")
    raw = cast(dict[str, Any], raw)
    entries = raw["components"]
    if type(entries) is not list or not 1 <= len(cast(list[Any], entries)) <= 4096:
        raise ValueError("correlated mixture requires bounded component arrays")
    if any(
        type(e) is not list or len(e) != 3 or type(e[2]) is not list
        for e in cast(list[Any], entries)
    ):
        raise ValueError("malformed correlated mixture component")
    return CorrelatedCoverageMixturePrior(
        coverage_plan_from_json(json.dumps(raw["template"])),
        tuple((e[0], e[1], tuple(e[2])) for e in cast(list[Any], entries)),
        raw["version"],
    )


def sample_correlated_mixture(prior: CorrelatedCoverageMixturePrior, *, rng: np.random.Generator):
    from r0.modules.generation.lib.mixture_sampling import SampledCoverageMixture, allocate_masses

    ordered = sorted(prior.components)
    capture = RawDrawLedger(limits=RawDrawLimits(draws=1, numbers=64, working_bytes=8 * 1024**2))
    with capture.transaction(rng) as (staged, ledger):
        initial = snapshot_generator(staged)
        factors = ledger.draw(
            staged,
            owner=("coverage-mixture",),
            role="shared-logit-factors",
            distribution="normal",
            shape=(len(ordered[0][2]),),
            parameters=(),
        )
        try:
            logits = [
                location + math.fsum(float(z) * w for z, w in zip(factors, weights, strict=True))
                for _, location, weights in ordered
            ]
        except (OverflowError, ValueError) as exc:
            raise ValueError("nonfinite correlated mixture logits; no repair") from exc
        if not all(math.isfinite(v) for v in logits):
            raise ValueError("nonfinite correlated mixture logits; no repair")
        with np.errstate(under="ignore", over="ignore", invalid="ignore"):
            shifted = np.asarray(logits) - max(logits)
            active = np.exp(shifted)
        if not np.isfinite(active).all() or np.any(active <= 0):
            raise ValueError("correlated mixture mass underflow; no clipping or retry")
        by_key = dict(zip((key for key, _, _ in ordered), map(float, active), strict=True))
        strata = sorted(prior.template.strata, key=lambda s: s.key)
        masses = tuple(by_key.get(s.key, 0.0) for s in strata)
        probabilities = np.asarray(masses) / sum(masses)
        if any(probabilities[i] <= 0 for i, s in enumerate(strata) if s.key in by_key):
            raise ValueError("correlated mixture probability underflow; no repair")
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
        if len(result.to_json().encode()) > 32 * 1024**2:
            raise ValueError("sampled mixture receipt exceeds 32 MiB")
    return result
