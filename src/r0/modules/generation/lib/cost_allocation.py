"""Exact cost-normalized quotas; estimates are inputs, never measured-runtime promises."""

import hashlib
import json
from dataclasses import dataclass, replace
from fractions import Fraction
from typing import Any, cast

from r0.modules.generation.lib.coverage import CoveragePlan


@dataclass(frozen=True, slots=True)
class GenerationCostEstimate:
    """Authored estimate in integer microseconds per proposed task, including failures.

    evidence identifies a retained local report or an authored assumption. A label
    is not verification of that report, nor proof of transferable throughput.
    """

    key: str
    microseconds: int
    evidence: str

    def __post_init__(self) -> None:
        if (
            type(self.key) is not str
            or not 1 <= len(self.key) <= 96
            or type(self.microseconds) is not int
            or not 1 <= self.microseconds <= 10**15
            or type(self.evidence) is not str
            or not 1 <= len(self.evidence) <= 2048
        ):
            raise ValueError(
                "cost estimate needs a key, positive bounded cost and evidence reference"
            )


def coverage_weight_shares(template: CoveragePlan) -> dict[str, Fraction]:
    """Interpret existing branch/leaf weights as residual compute shares."""
    hierarchy = template.hierarchy
    branches = dict(hierarchy.weights) if hierarchy is not None else {}
    result: dict[str, Fraction] = {}

    def visit(indices: list[int], prefix: tuple[str, ...], mass: Fraction) -> None:
        if hierarchy is None or len(prefix) == len(hierarchy.dimensions):
            denominator = sum(template.strata[i].weight for i in indices)
            if mass and not denominator:
                raise ValueError("positive compute branch has no positive leaf weight")
            for i in indices:
                s = template.strata[i]
                result[s.key] = mass * s.weight / denominator if denominator else Fraction(0)
            return
        dimension = hierarchy.dimensions[len(prefix)]
        children: dict[str, list[int]] = {}
        for i in indices:
            children.setdefault(dict(template.strata[i].tags)[dimension], []).append(i)
        denominator = sum(branches.get((*prefix, name), 1) for name in children)
        if mass and not denominator:
            raise ValueError("positive compute branch has no positive child weight")
        for name, child in sorted(children.items()):
            share = (
                mass * branches.get((*prefix, name), 1) / denominator
                if denominator
                else Fraction(0)
            )
            visit(child, (*prefix, name), share)

    visit(list(range(len(template.strata))), (), Fraction(1))
    return result


@dataclass(frozen=True, slots=True)
class CostAwareAllocation:
    template: CoveragePlan
    estimates: tuple[GenerationCostEstimate, ...]
    plan: CoveragePlan
    residual_probabilities: tuple[tuple[str, str], ...]
    estimated_microseconds: int
    estimate_limit_microseconds: int | None

    def to_json(self) -> str:
        document: dict[str, Any] = {
            "version": "cost-aware-allocation-v1",
            "template": json.loads(self.template.to_json()),
            "estimates": [
                {"key": e.key, "microseconds": e.microseconds, "evidence": e.evidence}
                for e in self.estimates
            ],
            "plan": json.loads(self.plan.to_json()),
            "residual_probabilities": self.residual_probabilities,
            "estimated_microseconds": self.estimated_microseconds,
            "estimate_limit_microseconds": self.estimate_limit_microseconds,
            "actual_compute": "NOT_MEASURED",
        }
        return json.dumps(document, sort_keys=True, separators=(",", ":"), allow_nan=False)

    @property
    def identity(self) -> str:
        return hashlib.sha256(self.to_json().encode()).hexdigest()


def allocate_cost_aware(
    template: CoveragePlan,
    estimates: tuple[GenerationCostEstimate, ...],
    *,
    estimate_limit_microseconds: int | None = None,
) -> CostAwareAllocation:
    """Reserve task floors; divide residual compute shares by per-task cost.

    Hierarchical weights specify compute shares, not task shares. Exact rational
    largest-remainder allocation resolves ties by key. Floors can dominate cost;
    a supplied estimate limit rejects the allocation rather than dropping floors.
    The resulting fixed plan uses ordinary coverage persistence and task IDs.
    """
    if type(template) is not CoveragePlan or type(estimates) is not tuple:
        raise ValueError("cost allocation requires a coverage template and tuple of estimates")
    if (
        len(estimates) != len(template.strata)
        or any(type(e) is not GenerationCostEstimate for e in estimates)
        or len({e.key for e in estimates}) != len(estimates)
        or {e.key for e in estimates} != {s.key for s in template.strata}
    ):
        raise ValueError("cost estimates must name every stratum exactly once")
    if estimate_limit_microseconds is not None and (
        type(estimate_limit_microseconds) is not int or estimate_limit_microseconds < 1
    ):
        raise ValueError("estimate limit must be a positive integer")
    ordered = sorted(template.strata, key=lambda s: s.key)
    costs = {e.key: e.microseconds for e in estimates}
    residual = template.total - sum(s.minimum for s in ordered)
    shares = coverage_weight_shares(template) if residual else {s.key: Fraction(0) for s in ordered}
    masses = [shares[s.key] / costs[s.key] for s in ordered]
    denominator = sum(masses)
    probabilities = [m / denominator if denominator else Fraction(0) for m in masses]
    quotas = [residual * p for p in probabilities]
    counts = [s.minimum + int(q) for s, q in zip(ordered, quotas, strict=True)]
    for i in sorted(
        range(len(ordered)), key=lambda i: (-(quotas[i] - int(quotas[i])), ordered[i].key)
    )[: template.total - sum(counts)]:
        counts[i] += 1
    estimated = sum(n * costs[s.key] for s, n in zip(ordered, counts, strict=True))
    if estimate_limit_microseconds is not None and estimated > estimate_limit_microseconds:
        raise ValueError("allocation exceeds estimate limit; coverage floors were not reduced")
    plan = replace(
        template,
        strata=tuple(replace(s, minimum=n, weight=0) for s, n in zip(ordered, counts, strict=True)),
        hierarchy=None,
        version="coverage-plan-v3" if template.shard_sizes else "coverage-plan-v1",
    )
    return CostAwareAllocation(
        template,
        tuple(sorted(estimates, key=lambda e: e.key)),
        plan,
        tuple((s.key, str(p)) for s, p in zip(ordered, probabilities, strict=True)),
        estimated,
        estimate_limit_microseconds,
    )


def cost_allocation_from_json(document: str) -> CostAwareAllocation:
    """Recompute the entire allocation; reject changed quotas or cost accounting."""
    from r0.modules.generation.lib.coverage import coverage_plan_from_json

    if type(document) is not str or len(document.encode()) > 32 * 1024**2:
        raise ValueError("cost allocation requires bounded JSON")
    raw = json.loads(document)
    if type(raw) is not dict:
        raise ValueError("invalid cost allocation document")
    raw = cast(dict[str, Any], raw)
    if raw.get("version") != "cost-aware-allocation-v1":
        raise ValueError("unknown cost allocation document")
    try:
        estimates = raw["estimates"]
        if type(estimates) is not list or not 1 <= len(cast(list[Any], estimates)) <= 4096:
            raise ValueError("cost estimates must be a bounded array")
        result = allocate_cost_aware(
            coverage_plan_from_json(json.dumps(raw["template"])),
            tuple(GenerationCostEstimate(**item) for item in cast(list[Any], estimates)),
            estimate_limit_microseconds=raw["estimate_limit_microseconds"],
        )
    except (KeyError, TypeError) as error:
        raise ValueError("invalid cost allocation fields") from error
    if result.to_json() != json.dumps(raw, sort_keys=True, separators=(",", ":"), allow_nan=False):
        raise ValueError("cost allocation differs from complete replay")
    return result
