"""Fresh edge-noise scale allocations over declared numerical and typed graphs."""

import json
from dataclasses import asdict

from r0.modules import priors as p
from r0.modules.generation.lib.campaign_edge_sources import edge_campaign_source
from r0.modules.generation.lib.construction import GraphConstruction
from r0.modules.generation.lib.coverage import CoverageStratum
from r0.modules.generation.lib.requests import RunRequest
from r0.modules.generation.lib.task_construction import per_task_construction


def edge_campaign_strata(
    *, seed: int, minimum: int, limits: p.CausalLimits | None, version: str
) -> tuple[CoverageStratum, ...]:
    cells: list[CoverageStratum] = []
    for aggregation in ("sum", "product", "mean", "max", "logsumexp", "weighted", "mlp"):
        for typed in (False, True):
            for task_type in ("regression", "binary", "multiclass"):
                for broad in (False, True):
                    source = edge_campaign_source(
                        aggregation, typed=typed, task_type=task_type, broad=broad, limits=limits
                    )
                    family = f"{aggregation}-{'typed' if typed else 'numeric'}"
                    for law in ("uniform", "log_uniform"):
                        for scope in ("shared", "node", "edge", "channel"):
                            prior = p.EdgeInnovationPrior(0.01, 1.0 if broad else 0.3, law, scope)
                            construction = per_task_construction(
                                GraphConstruction(
                                    json.dumps(
                                        {
                                            "topology": "edge-innovations",
                                            "source": asdict(source),
                                            "prior": asdict(prior),
                                        },
                                        sort_keys=True,
                                    ),
                                    seed,
                                )
                            )
                            shape = (
                                f"{task_type}-{'broad-joint' if broad else 'small'}-{law}-{scope}"
                            )
                            cells.append(
                                CoverageStratum(
                                    f"edge-noise.{family}.{shape}",
                                    RunRequest(
                                        source.task,
                                        seed,
                                        1,
                                        120,
                                        256 * 1024**2,
                                        group_size=8,
                                        causal_limits=limits,
                                        construction=construction,
                                    ),
                                    minimum=minimum,
                                    tags=(
                                        ("campaign", version),
                                        ("group", "edge-noise"),
                                        ("family", family),
                                        ("shape", shape),
                                        ("task", task_type),
                                        ("missingness", "none"),
                                        ("provenance", "r0-edge-scale-portfolio"),
                                    ),
                                )
                            )
    return tuple(cells)
