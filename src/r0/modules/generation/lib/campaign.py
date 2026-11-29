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

    V1 has 132 cells; V2 adds 8 TabForest, V3 adds 32 Mitra, V4 adds 24 direct-forest cells.
    V5 adds 48 actual-row typed first/warm-up cells; V6 adds 128 frequency cells. Quotas
    are r0 choices, not paper mixture weights or a downstream-quality claim.
    V7 adds 56 Xavier cells: seven architectures, two laws and four task shapes.
    V8 adds 276 Gamma-count/converter/prototype cells.
    V9 adds 672 fresh edge-noise scale cells.
    V10 adds 56 joint source/observation-policy cells.
    V11 adds 180 fresh I1 retry and I2 graph-proposal cells.
    V12 adds 24 k-means/farthest-point observation cells over fresh networks.
    See docs/generator-campaign-preset.md for omissions and pilot requirements.
    """
    if version == "generator-campaign-candidate-v13":
        from r0.modules.generation.lib.campaign_compositions import composition_campaign_strata

        previous = generator_campaign(
            total=total,
            seed=seed,
            shard_size=shard_size,
            minimum_per_stratum=minimum_per_stratum,
            causal_limits=causal_limits,
            version="generator-campaign-candidate-v12",
        )
        preserved = tuple(
            replace(
                cell,
                tags=tuple(
                    (key, version if key == "campaign" else value) for key, value in cell.tags
                ),
            )
            for cell in previous.strata
        )
        return replace(
            previous,
            strata=preserved
            + composition_campaign_strata(
                seed=seed, minimum=minimum_per_stratum, limits=causal_limits, version=version
            ),
        )
    if version == "generator-campaign-candidate-v12":
        from r0.modules.generation.lib.campaign_diverse_observations import (
            diverse_observation_campaign_strata,
        )

        previous = generator_campaign(
            total=total,
            seed=seed,
            shard_size=shard_size,
            minimum_per_stratum=minimum_per_stratum,
            causal_limits=causal_limits,
            version="generator-campaign-candidate-v11",
        )
        preserved = tuple(
            replace(
                cell,
                tags=tuple(
                    (key, version if key == "campaign" else value) for key, value in cell.tags
                ),
            )
            for cell in previous.strata
        )
        return replace(
            previous,
            strata=preserved
            + diverse_observation_campaign_strata(
                seed=seed, minimum=minimum_per_stratum, limits=causal_limits, version=version
            ),
        )
    if version not in (
        "generator-campaign-candidate-v1",
        "generator-campaign-candidate-v2",
        "generator-campaign-candidate-v3",
        "generator-campaign-candidate-v4",
        "generator-campaign-candidate-v5",
        "generator-campaign-candidate-v6",
        "generator-campaign-candidate-v7",
        "generator-campaign-candidate-v8",
        "generator-campaign-candidate-v9",
        "generator-campaign-candidate-v10",
        "generator-campaign-candidate-v11",
    ):
        raise ValueError("unsupported generator campaign version")
    if causal_limits is not None and type(causal_limits) is not p.CausalLimits:
        raise ValueError("campaign resource profile requires frozen CausalLimits")
    strata: list[CoverageStratum] = []
    modes = ("none", "mcar", "mar", "mnar-self", "row", "block", "monotone", "column")
    for index, (group, family) in enumerate(campaign_sources()):
        for variant, (shape, task) in enumerate(campaign_shapes()):
            request = campaign_request(
                group, family, task, seed=seed, variant=variant, causal_limits=causal_limits
            )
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
    if version in (
        "generator-campaign-candidate-v2",
        "generator-campaign-candidate-v3",
        "generator-campaign-candidate-v4",
        "generator-campaign-candidate-v5",
        "generator-campaign-candidate-v6",
        "generator-campaign-candidate-v7",
        "generator-campaign-candidate-v8",
        "generator-campaign-candidate-v9",
        "generator-campaign-candidate-v10",
        "generator-campaign-candidate-v11",
    ):
        from r0.modules.generation.lib.campaign_tabforest import tabforest_campaign_strata

        strata.extend(
            tabforest_campaign_strata(
                seed=seed,
                minimum=minimum_per_stratum,
                limits=causal_limits,
                version=version,
            )
        )
    if version in (
        "generator-campaign-candidate-v3",
        "generator-campaign-candidate-v4",
        "generator-campaign-candidate-v5",
        "generator-campaign-candidate-v6",
        "generator-campaign-candidate-v7",
        "generator-campaign-candidate-v8",
        "generator-campaign-candidate-v9",
        "generator-campaign-candidate-v10",
        "generator-campaign-candidate-v11",
    ):
        from r0.modules.generation.lib.campaign_mitra import mitra_campaign_strata

        strata.extend(
            mitra_campaign_strata(
                seed=seed, minimum=minimum_per_stratum, limits=causal_limits, version=version
            )
        )
    if version in (
        "generator-campaign-candidate-v4",
        "generator-campaign-candidate-v5",
        "generator-campaign-candidate-v6",
        "generator-campaign-candidate-v7",
        "generator-campaign-candidate-v8",
        "generator-campaign-candidate-v9",
        "generator-campaign-candidate-v10",
        "generator-campaign-candidate-v11",
    ):
        from r0.modules.generation.lib.campaign_direct_forest import direct_forest_campaign_strata

        strata.extend(
            direct_forest_campaign_strata(
                seed=seed, minimum=minimum_per_stratum, limits=causal_limits, version=version
            )
        )
    if version in (
        "generator-campaign-candidate-v5",
        "generator-campaign-candidate-v6",
        "generator-campaign-candidate-v7",
        "generator-campaign-candidate-v8",
        "generator-campaign-candidate-v9",
        "generator-campaign-candidate-v10",
        "generator-campaign-candidate-v11",
    ):
        from r0.modules.generation.lib.campaign_batch import batch_campaign_strata

        strata.extend(
            batch_campaign_strata(
                seed=seed, minimum=minimum_per_stratum, limits=causal_limits, version=version
            )
        )
    if version in (
        "generator-campaign-candidate-v6",
        "generator-campaign-candidate-v7",
        "generator-campaign-candidate-v8",
        "generator-campaign-candidate-v9",
        "generator-campaign-candidate-v10",
        "generator-campaign-candidate-v11",
    ):
        from r0.modules.generation.lib.campaign_frequency import frequency_campaign_strata

        strata.extend(
            frequency_campaign_strata(
                seed=seed, minimum=minimum_per_stratum, limits=causal_limits, version=version
            )
        )
    if version in (
        "generator-campaign-candidate-v7",
        "generator-campaign-candidate-v8",
        "generator-campaign-candidate-v9",
        "generator-campaign-candidate-v10",
        "generator-campaign-candidate-v11",
    ):
        from r0.modules.generation.lib.campaign_xavier import xavier_campaign_strata

        strata.extend(
            xavier_campaign_strata(
                seed=seed, minimum=minimum_per_stratum, limits=causal_limits, version=version
            )
        )
    if version in (
        "generator-campaign-candidate-v8",
        "generator-campaign-candidate-v9",
        "generator-campaign-candidate-v10",
        "generator-campaign-candidate-v11",
    ):
        from r0.modules.generation.lib.campaign_gamma import gamma_campaign_strata

        strata.extend(
            gamma_campaign_strata(
                seed=seed, minimum=minimum_per_stratum, limits=causal_limits, version=version
            )
        )
    if version in (
        "generator-campaign-candidate-v9",
        "generator-campaign-candidate-v10",
        "generator-campaign-candidate-v11",
    ):
        from r0.modules.generation.lib.campaign_edge import edge_campaign_strata

        strata.extend(
            edge_campaign_strata(
                seed=seed, minimum=minimum_per_stratum, limits=causal_limits, version=version
            )
        )
    if version in ("generator-campaign-candidate-v10", "generator-campaign-candidate-v11"):
        from r0.modules.generation.lib.campaign_observation import observation_campaign_strata

        strata.extend(
            observation_campaign_strata(
                seed=seed, minimum=minimum_per_stratum, limits=causal_limits, version=version
            )
        )
    if version == "generator-campaign-candidate-v11":
        from r0.modules.generation.lib.campaign_source_proposals import (
            source_proposal_campaign_strata,
        )

        strata.extend(
            source_proposal_campaign_strata(
                seed=seed, minimum=minimum_per_stratum, limits=causal_limits, version=version
            )
        )
    return CoveragePlan(
        tuple(strata),
        total,
        shard_size,
        version="coverage-plan-v2",
        hierarchy=CoverageHierarchy(("group", "family", "shape")),
    )
