"""Direct source variants with explicit per-row and per-dataset forest costs."""

from r0.modules import priors as p
from r0.modules.generation.lib.coverage import CoverageStratum
from r0.modules.generation.lib.requests import RunRequest


def direct_forest_campaign_strata(
    *, seed: int, minimum: int, limits: p.CausalLimits | None, version: str
) -> tuple[CoverageStratum, ...]:
    strata: list[CoverageStratum] = []
    for source, assignment in (("prose", "random-start-cycle"), ("algorithm4", "zero-start-cycle")):
        for per_row in (False, True):
            # Per-row custody scales with rows * trees * possible nodes, so its
            # bounded reference regime intentionally has fewer rows than frozen tasks.
            regimes = (
                (
                    ("regression", 32, 8, 3, 2, 2, 0),
                    ("binary", 16, 4, 5, 2, 3, 2),
                    ("multiclass", 16, 8, 8, 3, 2, 5),
                )
                if per_row
                else (
                    ("regression", 128, 64, 3, 5, 3, 0),
                    ("binary", 128, 16, 5, 4, 4, 2),
                    ("multiclass", 256, 32, 8, 6, 4, 5),
                )
            )
            for mixed in (False, True):
                ownership = "per-row" if per_row else "frozen"
                family = f"{source}-{ownership}-{'mixed' if mixed else 'numeric'}"
                for shape, rows, context, features, depth, estimators, classes in regimes:
                    recipe = p.DirectForestRecipe(
                        p.RecursiveForestPlan(
                            input_width=features,
                            intervals=((-3.0, 3.0),) * features,
                            estimators=estimators,
                            min_depth=1,
                            max_depth=depth,
                            terminal_probability=0.2,
                            task="classification" if classes else "regression",
                            leaf_mean=() if classes else (0.0,),
                            leaf_scale=() if classes else (1.0,),
                            classes=classes,
                            class_assignment=assignment if classes else "none",
                            tie_break="smallest" if classes else "none",
                            source=f"mitra-{source}-v1",
                            lifecycle="fresh-forest-per-row" if per_row else "frozen-function",
                            populations=rows if per_row else 1,
                        ),
                        p.MixedFeaturePlan(
                            categorical_fraction=(0.2, 0.8) if mixed else (0.0, 0.0)
                        ),
                        rows=rows,
                        context_rows=context,
                        limits=limits or p.CausalLimits(),
                    )
                    strata.append(
                        CoverageStratum(
                            f"direct-forest.{family}.{shape}",
                            RunRequest(
                                recipe,
                                seed,
                                1,
                                max_seconds=120,
                                max_bytes=256 * 1024**2,
                                group_size=8,
                                causal_limits=limits,
                            ),
                            minimum=minimum,
                            tags=(
                                ("campaign", version),
                                ("group", "direct-forest"),
                                ("family", family),
                                ("shape", shape),
                                ("task", shape),
                                ("missingness", "none"),
                                ("provenance", "source-shaped-r0"),
                            ),
                        )
                    )
    return tuple(strata)
