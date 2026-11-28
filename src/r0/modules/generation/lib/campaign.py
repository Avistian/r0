"""Versioned explicit candidate campaign, with floors and auditable exclusions."""

from dataclasses import replace

from r0.modules import priors as p
from r0.modules.generation.lib.campaign_templates import (
    campaign_request,
    campaign_shapes,
    campaign_sources,
)
from r0.modules.generation.lib.coverage import CoveragePlan, CoverageStratum
from r0.modules.generation.lib.coverage_hierarchy import CoverageHierarchy
from r0.modules.generation.lib.missingness_request import ObservationRequest


def generator_campaign(
    *,
    total: int = 100_000_000,
    seed: int = 30,
    shard_size: int = 128,
    minimum_per_stratum: int = 1000,
    causal_limits: p.CausalLimits | None = None,
    version: str = "generator-campaign-candidate-v1",
) -> CoveragePlan:
    """Plan only; generation requires an explicit bounded shard call.

    This candidate exposes 33 source choices in four task regimes. Its quotas
    are r0 choices, not paper mixture weights or a downstream-quality claim.
    See docs/generator-campaign-preset.md for omissions and pilot requirements.
    """
    if version != "generator-campaign-candidate-v1":
        raise ValueError("unsupported generator campaign version")
    if causal_limits is not None and type(causal_limits) is not p.CausalLimits:
        raise ValueError("campaign resource profile requires frozen CausalLimits")
    strata: list[CoverageStratum] = []
    modes = ("none", "mcar", "mar", "mnar-self", "row", "block", "monotone", "column")
    for index, (group, family) in enumerate(campaign_sources()):
        for variant, (shape, task) in enumerate(campaign_shapes()):
            request = campaign_request(group, family, task, seed=seed, variant=variant)
            if causal_limits is not None:
                request = replace(request, causal_limits=causal_limits)
            mode = modes[(index + 3 * variant) % len(modes)]
            if mode != "none":
                logistic = mode in ("mar", "mnar-self")
                columns = (
                    tuple(range(task.features - 1))
                    if mode == "mar"
                    else tuple(range(task.features))
                )
                plan = p.MissingnessPlan(
                    mode,
                    columns,
                    probability=None
                    if logistic
                    else (0.98 if shape == "wide-noisy" and mode == "mcar" else 0.15),
                    drivers=(task.features - 1,) if mode == "mar" else (),
                    coefficients=(0.5,) if mode == "mar" else (),
                    intercept=-1.5 if logistic else 0,
                    block_rows=8 if mode == "block" else 1,
                )
                request = replace(request, observation=ObservationRequest(plan, seed=seed))
            tags = (
                ("campaign", version),
                ("group", group),
                ("family", family),
                ("shape", shape),
                ("task", task.task_type),
                ("missingness", mode),
                ("provenance", "r0-portfolio"),
            )
            strata.append(
                CoverageStratum(
                    f"{group}.{family}.{shape}", request, minimum=minimum_per_stratum, tags=tags
                )
            )
    return CoveragePlan(
        tuple(strata),
        total,
        shard_size,
        version="coverage-plan-v2",
        hierarchy=CoverageHierarchy(("group", "family", "shape")),
    )
