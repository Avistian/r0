"""Small explicit shared-fit/ordered-observation cells over existing supported APIs."""

import json
from dataclasses import asdict, replace
from typing import Literal

from r0.modules import priors as p
from r0.modules.generation.lib.construction import GraphConstruction
from r0.modules.generation.lib.coverage import CoverageStratum
from r0.modules.generation.lib.ordered_observation_request import OrderedObservationRequest
from r0.modules.generation.lib.requests import RunRequest


def composition_campaign_strata(
    *, seed: int, minimum: int, limits: p.CausalLimits | None, version: str
) -> tuple[CoverageStratum, ...]:
    budget = limits or p.CausalLimits()
    cells: list[CoverageStratum] = []
    tasks: tuple[Literal["regression", "binary"], ...] = ("regression", "binary")
    for backend in ("rf", "extra_trees", "gbdt", "xgboost"):
        for task_type in tasks:
            task = p.LinearRecipe(
                rows=32,
                context_rows=16,
                features=1,
                signal_features=1,
                active_features=1,
                task_type=task_type,
                classes=0 if task_type == "regression" else 2,
            )
            source = p.FunctionalCausalRecipe(
                task,
                (
                    p.FunctionalCausalNode(
                        (), p.FrozenLinearFunction(((1.0,),)), p.JointRootBase("gaussian", 1)
                    ),
                    p.FunctionalCausalNode((0,), p.FrozenLinearFunction(((1.0,),))),
                    p.FunctionalCausalNode((0,), p.FrozenLinearFunction(((2.0,),))),
                ),
                ((1 if task_type == "regression" else 0, 0),),
                ((2, 0),),
                budget,
            )
            if task_type == "binary":
                source = replace(
                    source,
                    nodes=(
                        *source.nodes,
                        p.FunctionalCausalNode((1, 2), p.FrozenLinearFunction(((0.5, 0.5),))),
                    ),
                    target=((3, 0),),
                )
            pool = p.PopulationTreePlan(
                rows=32,
                depth=2,
                task="regression" if task_type == "regression" else "classification",
                classes=2,
            )
            second = (
                p.PopulationXGBoostPlan(
                    input_width=1,
                    output_width=1,
                    rows=32,
                    depth=2,
                    estimators=2,
                    objective="reg:squarederror"
                    if task_type == "regression"
                    else "binary:logistic",
                )
                if backend == "xgboost"
                else p.PopulationTreePlan(
                    rows=32,
                    depth=2,
                    estimators=2,
                    family=backend,
                    task=pool.task,
                    classes=2,
                )
            )
            for mode in ("full", "shared-bootstrap", "independent-bootstrap"):
                controls = {
                    "topology": "shared-population-fit",
                    "skeleton": asdict(source),
                    "fits": [
                        {"node": 1, "plan": asdict(pool)},
                        {"node": 2, "plan": asdict(second)},
                    ],
                    "population": {
                        "kind": "sampled",
                        "plan": asdict(pool),
                        "mixed": asdict(p.MixedFitPopulation(categorical_fraction=(0.0, 0.0))),
                        "provenance": "V13 r0 numeric pool independent of episode rows",
                    },
                    "resampling": {"kind": "fixed", "mode": mode, "rows": 32},
                }
                for severity in ("mild", "strong"):
                    stages: tuple[p.ObservationStage, ...] = ()
                    if severity == "strong":
                        stages = (
                            p.MaskObservationStage(
                                p.MissingnessPlan("mcar", (0,), probability=0.25)
                            ),
                            p.ImputationObservationStage((p.ImputationSpec(0),)),
                        )
                    stages += (
                        p.MeasurementObservationStage(
                            (
                                p.MeasurementStage(
                                    "gaussian-noise",
                                    (0,),
                                    parameters=(("scale", 0.05 if severity == "mild" else 0.3),),
                                ),
                            )
                        ),
                        p.MomentObservationStage((p.SupportMomentSpec(0),)),
                    )
                    sequence = p.ObservationSequence(stages, limits=budget)
                    cells.append(
                        CoverageStratum(
                            f"composition-shared.{backend}.{task_type}.{mode}.{severity}",
                            RunRequest(
                                task,
                                seed,
                                1,
                                max_seconds=60,
                                max_bytes=32 * 1024**2,
                                causal_limits=budget,
                                construction=GraphConstruction(
                                    json.dumps(controls, sort_keys=True), seed
                                ),
                                observation=OrderedObservationRequest.from_sequence(
                                    sequence, seed=seed
                                ),
                            ),
                            minimum=minimum,
                            tags=(
                                ("campaign", version),
                                ("group", "composition-shared"),
                                ("family", f"dt-{backend}"),
                                ("shape", f"{task_type}-{mode}-{severity}"),
                                ("task", task_type),
                                ("missingness", "none" if severity == "mild" else "mcar"),
                                ("provenance", "r0-composition-coverage"),
                            ),
                        )
                    )
    return tuple(cells)
