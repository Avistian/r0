"""Bind task geometry into existing fitted and directly sampled forest priors."""

from dataclasses import asdict
from typing import Any

from r0.modules import priors as p


def family_tree_components() -> dict[str, Any]:
    catalog: dict[str, Any] = {}
    dimensions = {name: {"$dimension": name} for name in ("rows", "context_rows", "split")}
    for family in ("dt", "extra_trees", "rf", "gbdt"):
        recipe = asdict(p.MitraRecipe(plan=p.PopulationTreePlan(family=family)))
        recipe.update(dimensions)
        recipe["plan"].update(
            input_width={"$dimension": "features"},
            task={"$dimension": "prediction-kind"},
            classes={"$dimension": "classification-cap"},
        )
        catalog["fitted-tree/" + family] = {
            "mechanism": {"recipe": recipe},
            "sampled": ["Existing Mitra synthetic fit populations", "Backend tree fitting draws"],
            "fixed_or_missing_law": [
                "Fit size, depth, estimator count and learning rate",
                "Mixed-fit numerical settings are explicit adaptations",
            ],
        }
    recipe = asdict(p.DirectForestRecipe())
    recipe.update(dimensions)
    plan = recipe["plan"]
    plan.update(
        input_width={"$dimension": "features"},
        task={"$dimension": "prediction-kind"},
        classes={"$dimension": "classes"},
        intervals={"$dimension": "repeat-features", "pattern": [[-3.0, 3.0]]},
        leaf_mean={"$dimension": "task-choice", "regression": [0.0], "classification": []},
        leaf_scale={"$dimension": "task-choice", "regression": [1.0], "classification": []},
        class_assignment={
            "$dimension": "task-choice",
            "regression": "none",
            "classification": "random-start-cycle",
        },
        tie_break={"$dimension": "task-choice", "regression": "none", "classification": "smallest"},
    )
    catalog["tree/direct-forest"] = {
        "mechanism": {"recipe": recipe},
        "sampled": [
            "Existing recursive forest splits, stopping, and leaf laws",
            "Mixed-feature population",
        ],
        "fixed_or_missing_law": [
            "Explicit depth/count/interval controls",
            "Mitra prose lifecycle; distinct from per-row Algorithm 5 variant",
        ],
    }
    return catalog
