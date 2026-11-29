"""Explicit Xavier law, architecture and task-shape coverage with fresh networks."""

import json
from dataclasses import asdict

from r0.modules import priors as p
from r0.modules.generation.lib.campaign_templates import NETWORKS, campaign_shapes
from r0.modules.generation.lib.construction import GraphConstruction
from r0.modules.generation.lib.coverage import CoverageStratum
from r0.modules.generation.lib.requests import RunRequest
from r0.modules.generation.lib.task_construction import per_task_construction


def xavier_campaign_strata(
    *, seed: int, minimum: int, limits: p.CausalLimits | None, version: str
) -> tuple[CoverageStratum, ...]:
    cells: list[CoverageStratum] = []
    for architecture in NETWORKS:
        for law in ("xavier-normal", "xavier-uniform"):
            family = f"{architecture}-{law}"
            for variant, (shape, task) in enumerate(campaign_shapes()):
                outputs = task.classes if task.task_type == "multiclass" else 1
                prior = p.NetworkSamplingRequest(
                    task.features,
                    (16, 16, outputs),
                    families=(architecture,),
                    weight_laws=(law,),
                    fan_in=False,
                    activations=(
                        p.CausalActivation("tanh"),
                        p.CausalActivation("relu"),
                        p.CausalActivation("sin"),
                    ),
                    homogeneous=variant % 2 == 0,
                    limits=limits or p.CausalLimits(),
                )
                controls = {
                    "topology": "network",
                    "task": asdict(task),
                    "network_prior": asdict(prior),
                    "root": asdict(
                        p.JointRootBase("uniform" if variant % 2 else "gaussian", task.features)
                    ),
                }
                construction = per_task_construction(
                    GraphConstruction(json.dumps(controls, sort_keys=True), seed)
                )
                request = RunRequest(
                    task,
                    seed,
                    1,
                    max_seconds=120,
                    max_bytes=256 * 1024**2,
                    group_size=8,
                    causal_limits=limits,
                    construction=construction,
                )
                cells.append(
                    CoverageStratum(
                        f"xavier.{family}.{shape}",
                        request,
                        minimum=minimum,
                        tags=(
                            ("campaign", version),
                            ("group", "xavier"),
                            ("family", family),
                            ("shape", shape),
                            ("task", task.task_type),
                            ("missingness", "none"),
                            ("provenance", "r0-xavier-portfolio"),
                        ),
                    )
                )
    return tuple(cells)
