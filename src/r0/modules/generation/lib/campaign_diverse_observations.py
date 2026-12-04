"""Explicit bounded selector/source/task coverage; no claim of a paper training mix."""

import json
from dataclasses import asdict
from typing import Literal

from r0.modules import priors as p
from r0.modules.generation.lib.construction import GraphConstruction
from r0.modules.generation.lib.coverage import CoverageStratum
from r0.modules.generation.lib.requests import RunRequest


def diverse_observation_campaign_strata(
    *, seed: int, minimum: int, limits: p.CausalLimits | None, version: str
) -> tuple[CoverageStratum, ...]:
    budget = limits or p.CausalLimits()
    tasks: tuple[tuple[Literal["regression", "binary", "multiclass"], int], ...] = (
        ("regression", 0),
        ("binary", 2),
        ("multiclass", 3),
    )
    strata: list[CoverageStratum] = []
    for method in ("kmeans", "farthest-point"):
        for architecture in ("dense", "residual"):
            for task_type, classes in tasks:
                for shape, rows, features, hidden in (
                    ("compact", 32, 2, 8),
                    ("wider-noisy", 64, 4, 12),
                ):
                    task = p.LinearRecipe(
                        rows=rows,
                        context_rows=rows // 2,
                        features=features,
                        signal_features=features,
                        active_features=features,
                        task_type=task_type,
                        classes=classes,
                    )
                    outputs = classes if task_type == "multiclass" else 1
                    prior = p.NetworkSamplingRequest(
                        features,
                        (hidden, hidden, outputs),
                        families=(architecture,),
                        weight_laws=("xavier-normal", "xavier-uniform"),
                        fan_in=False,
                        dropout=0,
                        limits=budget,
                    )
                    source = {
                        "topology": "network",
                        "task": asdict(task),
                        "network_prior": asdict(prior),
                        "root": asdict(
                            p.JointRootBase(
                                "gaussian" if shape == "compact" else "uniform", features
                            )
                        ),
                    }
                    if shape == "wider-noisy":
                        source = {
                            "topology": "network-innovations",
                            "source": source,
                            "statistics": asdict(
                                p.NetworkInnovationRequest(
                                    p.NetworkScalarPrior(family="uniform", low=0.01, high=0.1)
                                )
                            ),
                            "plan": None,
                        }
                    controls = {
                        "topology": "diverse-network-observations",
                        "source": source,
                        "task": asdict(task),
                        "selector": asdict(
                            p.DiversitySelectionPlan(
                                method=method, calibration_rows=32, max_iterations=16
                            )
                        ),
                    }
                    strata.append(
                        CoverageStratum(
                            f"diverse-observation.{method}.{architecture}.{task_type}.{shape}",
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
                            ),
                            minimum=minimum,
                            tags=(
                                ("campaign", version),
                                ("group", "diverse-observation"),
                                ("family", f"{method}-{architecture}"),
                                ("shape", f"{task_type}-{shape}"),
                                ("task", task_type),
                                ("missingness", "none"),
                                ("provenance", "r0-selector-adaptation"),
                            ),
                        )
                    )
    return tuple(strata)
