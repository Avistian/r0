"""Frozen finite r0 exploration plan; not a reconstructed paper mixture."""

from dataclasses import asdict, replace
from typing import Any, cast

import numpy as np

from r0.modules import priors as p

NETWORKS = ("dense", "individual-sparse", "block-sparse", "skip", "residual", "irregular", "gated")
GRAPHS = (
    "forward",
    "layered",
    "redirection",
    "cauchy",
    "attachment",
    "motif-chain",
    "motif-fork",
    "motif-collider",
    "motif-rewrites",
    "disconnected",
)
FAMILIES = tuple(f"network:{f}" for f in NETWORKS) + tuple(f"graph:{f}" for f in GRAPHS)


def plan() -> list[dict[str, Any]]:
    return [
        {
            "family": family,
            "seed": 4100 + index,
            "task_id": family_id * 100 + index,
            "task_type": ("regression", "binary", "multiclass")[index % 3],
            "index": index,
        }
        for family_id, family in enumerate(FAMILIES)
        for index in range(12)
    ]


def build(case: dict[str, Any]) -> tuple[Any, dict[str, Any]]:
    family = case["family"].split(":")[1]
    index: int = case["index"]
    seed: int = case["seed"]
    controls = p.LinearRecipe(
        rows=64,
        context_rows=32,
        features=3,
        signal_features=3,
        active_features=3,
        task_type=case["task_type"],
        classes={"regression": 0, "binary": 2, "multiclass": 3}[case["task_type"]],
    )
    if case["family"].startswith("network:"):
        outputs = controls.classes if controls.task_type == "multiclass" else 1
        request = p.NetworkSamplingRequest(
            input_width=3,
            widths=((4, 6, 8)[index % 3],) * (1 + index % 4) + (outputs,),
            families=(family,),
            dropout=(0.0, 0.3, 0.7)[index % 3],
            weight_laws=("normal", "uniform"),
            activations=(
                p.CausalActivation("tanh"),
                p.CausalActivation("relu"),
                p.CausalActivation(),
            ),
        )
        network = p.sample_network(
            request,
            named_rng=np.random.default_rng(seed),
            raw_rng=np.random.default_rng(seed + 1000),
        )
        return p.NetworkRecipe(controls, network), asdict(request)
    if family in ("forward", "layered", "redirection"):
        profile = ("causal-affine-v1", "causal-preferences-v1", "causal-exogenous-v1")[index % 3]
        return p.sample_recipe(
            family, task=controls, seed=seed, task_id=case["task_id"], profile=profile
        ), {"profile": profile, "task": asdict(controls)}
    topology = (
        p.CauchyGraphPrior(nodes=6 + index % 3, offset=float(index % 3 - 1))
        if family == "cauchy"
        else p.AttachmentGraphPrior(
            nodes=6 + index % 3, edges_per_node=1 + index % 2, components=1 + index % 2
        )
        if family == "attachment"
        else p.AttachmentGraphPrior(nodes=6, components=6)
        if family == "disconnected"
        else p.MotifGraphPrior(depth=2, motifs=(family.removeprefix("motif-"),))
        if family != "motif-rewrites"
        else p.MotifGraphPrior(
            depth=2, rewrite_steps=6, rewrite_kinds=("redirect", "path", "bypass")
        )
    )
    functions = p.JointFunctionPrior(
        functions="lin,quad,gp", frequencies=4, matrix=p.JointMatrixPrior(families=("gaussian",))
    )
    request = p.GeometryGraphRequest(
        topology=topology,
        task=controls,
        width_prior=p.JointWidthPrior(low=1, high=3),
        calibration_rows=16,
        root_prior=p.JointRootPrior(families=("gaussian", "uniform"), function=functions),
        function_prior=functions,
        mode=("local", "global", "meta")[index % 3],
    )
    streams = [np.random.default_rng(seed + i * 1000) for i in range(4)]
    return p.sample_geometry_graph(
        request,
        named_rng=streams[0],
        raw_rng=streams[1],
        calibration_rng=streams[2],
        fit_rng=streams[3],
    ), asdict(request)


def parents(recipe: Any) -> tuple[tuple[int, ...], ...]:
    if isinstance(recipe, p.NetworkRecipe):
        return (
            (),
            *(
                tuple(sorted(set(b.parents) | {s.source for s in b.skips}))
                for b in recipe.function.blocks
            ),
        )
    runtime = (
        recipe if isinstance(recipe, (p.CausalRecipe, p.FunctionalCausalRecipe)) else recipe.runtime
    )
    return tuple(node.parents for node in runtime.nodes)


def zero_control(recipe: Any) -> p.FunctionalCausalRecipe:
    """Authored zero-mechanism control on the same graph; never relabel as a prior draw."""
    runtime = (
        recipe if isinstance(recipe, (p.CausalRecipe, p.FunctionalCausalRecipe)) else recipe.runtime
    )
    widths: tuple[int, ...] = tuple(
        len(cast(Any, n).bias)
        if isinstance(recipe, p.CausalRecipe)
        else cast(Any, n).function.output_width
        for n in runtime.nodes
    )
    nodes: list[p.FunctionalCausalNode] = []
    for i, node in enumerate(runtime.nodes):
        incoming = sum(widths[j] for j in node.parents) if node.parents else widths[i]
        function = p.FrozenLinearFunction(tuple((0.0,) * incoming for _ in range(widths[i])))
        nodes.append(
            p.FunctionalCausalNode(
                node.parents,
                function,
                None if node.parents else p.JointRootBase("gaussian", widths[i]),
            )
        )
    return p.FunctionalCausalRecipe(runtime.task, tuple(nodes), runtime.observed, runtime.target)


def saturated_control(recipe: Any) -> p.FunctionalCausalRecipe:
    """Explicit constant tanh(100) control; independent finite-precision expectation is one."""
    base = zero_control(recipe)
    return replace(
        base,
        nodes=tuple(
            replace(
                node,
                pipeline=p.CausalNodePipeline(
                    node.function.output_width,
                    stages=(p.CausalActivation("tanh", (("input_shift", 100.0),)),),
                ),
            )
            for node in base.nodes
        ),
    )
