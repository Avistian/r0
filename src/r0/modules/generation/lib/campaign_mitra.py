"""Explicit fitted Mitra backend, task, feature-law and shape coverage cells."""

from r0.modules import priors as p
from r0.modules.generation.lib.coverage import CoverageStratum
from r0.modules.generation.lib.requests import RunRequest


def mitra_campaign_strata(
    *, seed: int, minimum: int, limits: p.CausalLimits | None, version: str
) -> tuple[CoverageStratum, ...]:
    # All shape/backend settings are explicit r0 coverage choices. The paper
    # does not disclose a joint sampler for these hyperparameters.
    regimes = (
        ("small-regression", "regression", 32, 4, 4, 32, 3, 2, 2),
        ("binary", "classification", 128, 64, 8, 128, 6, 4, 2),
        ("multiclass", "classification", 256, 32, 16, 256, 12, 8, 5),
        ("wide-regression", "regression", 256, 128, 64, 1024, 25, 8, 2),
    )
    strata: list[CoverageStratum] = []
    for backend in ("dt", "extra_trees", "rf", "gbdt"):
        for categorical in (False, True):
            family = f"{backend}-{'mixed' if categorical else 'numeric'}"
            for shape, task, rows, context, features, base, depth, estimators, classes in regimes:
                recipe = p.MitraRecipe(
                    p.PopulationTreePlan(
                        family=backend,
                        task=task,
                        input_width=features,
                        rows=base,
                        depth=depth,
                        estimators=estimators,
                        classes=classes,
                    ),
                    p.MixedFitPopulation(
                        categorical_fraction=(0.2, 0.8) if categorical else (0.0, 0.0),
                        probabilities="dirichlet-r0"
                        if shape == "wide-regression" and categorical
                        else "uniform",
                    ),
                    rows=rows,
                    context_rows=context,
                    limits=limits or p.CausalLimits(),
                )
                strata.append(
                    CoverageStratum(
                        f"mitra.{family}.{shape}",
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
                            ("group", "mitra"),
                            ("family", family),
                            ("shape", shape),
                            ("task", recipe.task.task_type),
                            ("missingness", "none"),
                            ("provenance", "source-shaped-r0"),
                        ),
                    )
                )
    return tuple(strata)
