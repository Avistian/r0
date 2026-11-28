"""Explicit candidate portfolio controls; no execution or implicit repair."""

import json
from dataclasses import asdict, replace
from typing import Any

from r0.modules import priors as p
from r0.modules.generation.lib.construction import GraphConstruction
from r0.modules.generation.lib.requests import RecipeSampling, RunRequest
from r0.modules.generation.lib.task_construction import per_task_construction
from r0.modules.generation.lib.tree_ensemble_prior import TreeEnsemblePrior

ANALYTIC = (
    "linear",
    "grouped",
    "polynomial",
    "quadratic",
    "rff",
    "periodic",
    "radial",
    "sinusoidal",
    "gp",
    "composition",
)
NETWORKS = ("dense", "individual-sparse", "block-sparse", "skip", "residual", "irregular", "gated")
FUNCTIONS = ("mlp", "tree", "disc", "lin", "quad", "gp", "em", "prod")
TREES = ("hard", "soft", "hard-pruned", "soft-pruned")


def campaign_shapes() -> tuple[tuple[str, p.LinearRecipe], ...]:
    return (
        (
            "small-context",
            p.LinearRecipe(
                rows=32, context_rows=4, features=4, signal_features=4, active_features=2
            ),
        ),
        (
            "binary",
            p.LinearRecipe(
                rows=128,
                context_rows=64,
                features=8,
                signal_features=8,
                active_features=4,
                task_type="binary",
                classes=2,
                separation=0.5,
            ),
        ),
        (
            "rare-multiclass",
            p.LinearRecipe(
                rows=128,
                context_rows=16,
                features=8,
                signal_features=8,
                active_features=4,
                task_type="multiclass",
                classes=5,
                separation=2,
                class_offsets=(0.0, -1.0, -2.0, -3.0, -4.0),
            ),
        ),
        (
            "wide-noisy",
            p.LinearRecipe(
                rows=64,
                context_rows=8,
                features=32,
                signal_features=32,
                active_features=4,
                noise_ratio=1,
            ),
        ),
    )


def campaign_sources() -> tuple[tuple[str, str], ...]:
    return (
        *(("analytic", v) for v in ANALYTIC),
        *(("causal", v) for v in ("forward", "layered", "redirection")),
        *(("network", v) for v in NETWORKS),
        *(("structural", v) for v in FUNCTIONS),
        *(("tree", v) for v in TREES),
        ("ensemble", "dirichlet"),
    )


def campaign_request(
    group: str,
    family: str,
    task: p.LinearRecipe,
    *,
    seed: int,
    variant: int,
    causal_limits: p.CausalLimits | None = None,
) -> RunRequest:
    base = RunRequest(
        task,
        seed,
        1,
        max_seconds=120,
        max_bytes=256 * 1024**2,
        group_size=8,
        causal_limits=causal_limits,
    )
    if group in ("analytic", "causal"):
        return replace(
            base,
            sampling=RecipeSampling(
                family, "broad-v1" if group == "analytic" else "causal-activated-v1"
            ),
        )
    outputs = task.classes if task.task_type == "multiclass" else 1
    controls: dict[str, Any]
    if group == "network":
        controls = {
            "topology": "network",
            "task": asdict(task),
            "network_prior": asdict(
                p.NetworkSamplingRequest(
                    task.features,
                    (16, 16, outputs),
                    families=(family,),
                    weight_laws=("normal", "uniform", "student_t"),
                    activations=(
                        p.CausalActivation("tanh"),
                        p.CausalActivation("relu"),
                        p.CausalActivation("sin"),
                    ),
                    homogeneous=variant % 2 == 0,
                    limits=causal_limits or p.CausalLimits(),
                )
            ),
            "root": asdict(
                p.JointRootBase("uniform" if variant % 2 else "gaussian", task.features)
            ),
        }
    elif group == "structural":
        controls = {
            "topology": "explicit",
            "task": asdict(task),
            "parents": [[], [0], [0, 1]],
            "widths": [task.features, 8, outputs],
            "observed": [[0, j] for j in range(task.features)],
            "target": [[2, j] for j in range(outputs)],
            "calibration_rows": 64,
            "root_families": ["gaussian", "uniform", "ball", "covariance"],
            "function_prior": asdict(
                p.JointFunctionPrior(
                    functions=family,
                    frequencies=32,
                    max_discretization_cardinality=16,
                    matrix=p.JointMatrixPrior(families=("gaussian",)),
                )
            ),
            "mode": "meta",
        }
    elif group in ("tree", "ensemble"):
        members = [
            asdict(p.TreeExtensionRequest(task, families=(f,), max_depth=3))
            for f in ((family,) if group == "tree" else ("hard", "soft", "hard-pruned"))
        ]
        controls = (
            {"topology": "tree-extension", "request": members[0]}
            if group == "tree"
            else {
                "topology": "tree-ensemble",
                "members": members,
                "weights": [],
                "reduction": "mean",
                "prior": asdict(
                    TreeEnsemblePrior(min_members=1, max_members=4, weight_law="dirichlet")
                ),
            }
        )
    else:
        raise ValueError("unknown campaign source group")
    construction = GraphConstruction(json.dumps(controls, sort_keys=True), seed)
    if group in ("network", "structural"):
        construction = per_task_construction(construction)
    return replace(base, construction=construction)
