"""Authored engineering strata; neither paper weights nor coverage certification."""

from r0.modules import generation as g
from r0.modules import priors as p
from r0.modules.delivery.lib.contracts import Manifest, TaskSpec
from r0.modules.episodes import TaskType


def build_manifest(*, per_stratum: int = 1, small: bool = False, seed: int = 33) -> Manifest:
    if type(per_stratum) is not int or not 1 <= per_stratum <= 64:
        raise ValueError("per_stratum must be 1..64")
    tasks: list[TaskSpec] = []
    for i in range(per_stratum):
        for cell, name in enumerate(
            ("smooth", "noisy", "binary", "multiclass", "forest", "gp", "categorical", "missing")
        ):
            little = small or cell in (0, 5, 6)
            rows, context, width = (16, 8, 2) if little else (128, 96, 8)
            kind: TaskType = "binary" if cell == 2 else "multiclass" if cell == 3 else "regression"
            controls = p.LinearRecipe(
                rows=rows,
                context_rows=context,
                features=width,
                signal_features=width,
                active_features=width,
                task_type=kind,
                classes=2 if cell == 2 else 3 if cell == 3 else 0,
                noise_ratio=0 if cell in (2, 3, 5) else 2 if cell == 1 else 0.1,
                separation=2 if cell == 2 else 1,
            )
            recipe: p.Recipe = controls
            sampling = None
            observation = None
            if cell < 4:
                sampling = g.RecipeSampling("periodic" if cell == 2 else "polynomial")
            elif cell == 4:
                recipe = p.DirectForestRecipe(rows=rows, context_rows=context)
            elif cell == 5:
                recipe = p.PFNGPHyperpriorRecipe(
                    controls, p.InputDistribution(distribution="uniform"), prior="gamma-matern52"
                )
            elif cell == 6:
                plan = p.PaperCategorizationPlan(
                    profile="m2",
                    columns=(0, 1),
                    cardinalities=(3, 5),
                    fraction=(1.0, 1.0),
                    shuffle_fraction=(1.0, 1.0),
                    fit_scope="population",
                    replacement=True,
                )
                observation = g.OrderedObservationRequest.from_sequence(
                    p.ObservationSequence((p.PaperCategorizationObservationStage(plan),))
                )
            else:
                observation = g.OrderedObservationRequest.from_sequence(
                    p.ObservationSequence(
                        (p.MaskObservationStage(p.MissingnessPlan("mcar", (0,), probability=0.2)),)
                    )
                )
            request = g.RunRequest(
                recipe,
                seed=seed,
                start=i * 8 + cell,
                count=1,
                max_seconds=30,
                max_bytes=8 * 2**20,
                sampling=sampling,
                observation=observation,
            )
            tasks.append(TaskSpec(name, request))
    return Manifest(tuple(tasks))
