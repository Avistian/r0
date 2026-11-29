"""Explicit Dirichlet balance strata over fresh regression graph sources."""

from dataclasses import replace

from r0.modules import priors as p
from r0.modules.generation.lib.campaign_batch import batch_campaign_strata
from r0.modules.generation.lib.class_frequency_construction import class_frequency_construction
from r0.modules.generation.lib.coverage import CoverageStratum


def frequency_campaign_strata(
    *, seed: int, minimum: int, limits: p.CausalLimits | None, version: str
) -> tuple[CoverageStratum, ...]:
    profiles = (
        ("binary-sparse", (0.2, 0.2)),
        ("binary-concentrated", (10.0, 10.0)),
        ("multiclass-sparse", (0.2, 0.2, 0.2)),
        ("multiclass-asymmetric", (0.2, 0.5, 2.0)),
    )
    cells: list[CoverageStratum] = []
    for source in batch_campaign_strata(seed=seed, minimum=minimum, limits=limits, version=version):
        assert isinstance(source.request.recipe, p.LinearRecipe)
        if source.request.recipe.task_type != "regression":
            continue
        construction = source.request.construction
        assert construction is not None
        family = dict(source.tags)["family"]
        for profile, concentration in profiles:
            for population in ("support", "population"):
                adapted = class_frequency_construction(
                    construction, p.ClassFrequencyPrior(concentration), population=population
                )
                task = p.recipe_from_dict(adapted.task_record())
                assert isinstance(task, p.LinearRecipe)
                request = replace(source.request, recipe=task, construction=adapted)
                shape = f"{profile}-{population}"
                cells.append(
                    CoverageStratum(
                        f"frequency.{family}.{shape}",
                        request,
                        minimum=minimum,
                        tags=(
                            ("campaign", version),
                            ("group", "frequency"),
                            ("family", family),
                            ("shape", shape),
                            ("task", task.task_type),
                            ("missingness", "none"),
                            ("provenance", "r0-quantile-adapter"),
                        ),
                    )
                )
    return tuple(cells)
