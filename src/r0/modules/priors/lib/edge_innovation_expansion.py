"""Compile per-edge Gaussian innovations into explicit latent structural nodes."""

from dataclasses import dataclass, replace

from r0.modules.priors.lib.activation_sampling import finite_number
from r0.modules.priors.lib.converted_causal_records import (
    ConvertedCausalNode,
    ConvertedCausalRecipe,
)
from r0.modules.priors.lib.frozen_function_primitives import FrozenLinearFunction
from r0.modules.priors.lib.frozen_parent_function import FrozenParentFunction
from r0.modules.priors.lib.functional_causal import FunctionalCausalRecipe
from r0.modules.priors.lib.functional_causal_node import FunctionalCausalNode

type EdgeSource = FunctionalCausalRecipe | ConvertedCausalRecipe


def edge_source_nodes(source: EdgeSource) -> tuple[FunctionalCausalNode, ...]:
    return (
        tuple(n.equation for n in source.nodes)
        if isinstance(source, ConvertedCausalRecipe)
        else source.nodes
    )


@dataclass(frozen=True, slots=True)
class EdgeInnovationExpansion:
    source: EdgeSource
    scales: tuple[tuple[tuple[float, ...], ...], ...]
    runtime: EdgeSource
    logical_nodes: tuple[int, ...]
    edge_nodes: tuple[tuple[int, ...], ...]
    version: str = "edge-innovation-expansion-r0-v1"


def expand_edge_innovations(
    source: EdgeSource,
    scales: tuple[tuple[tuple[float, ...], ...], ...],
) -> EdgeInnovationExpansion:
    """Each child transform receives its own noise before the original reducer.

    Scales list incoming parents in their declared order. An optional joint
    member remains noise-free here; the original node's post-reduction noise and
    pipeline remain unchanged. Root scales must be empty. A single-parent node
    needs no explicit parent-composition wrapper. Multi-parent joint-only
    functions cannot be interpreted as separate edge mappings and are rejected.
    """
    if type(source) not in (
        FunctionalCausalRecipe,
        ConvertedCausalRecipe,
    ) or source.version not in ("functional-causal-v1", "converted-causal-v1"):
        raise ValueError("edge expansion requires an authored functional or converted recipe")
    equations = edge_source_nodes(source)
    if type(scales) is not tuple or len(scales) != len(source.nodes):
        raise ValueError("edge scales must align with all logical nodes")
    source.admit()
    added = sum(
        len(n.parents)
        + int(isinstance(n.function, FrozenParentFunction) and n.function.joint is not None)
        for n in equations
        if n.parents
    )
    if len(source.nodes) + added > source.limits.nodes:
        raise ValueError("expanded edge node count exceeds limit before construction")
    identity_numbers = sum(
        n.function.output_width**2
        * (
            len(n.parents)
            + int(isinstance(n.function, FrozenParentFunction) and n.function.joint is not None)
        )
        for n in equations
        if n.parents
    )
    if (
        identity_numbers > source.limits.parameters
        or 128 * identity_numbers > source.limits.working_bytes
    ):
        raise ValueError("edge identity geometry exceeds resource limit before construction")
    nodes: list[FunctionalCausalNode] = []
    logical: list[int] = []
    edges: list[tuple[int, ...]] = []
    for node, factors in zip(equations, scales, strict=True):
        width = node.function.output_width
        if (
            type(factors) is not tuple
            or len(factors) != len(node.parents)
            or any(
                type(s) is not tuple
                or len(s) != width
                or any(not finite_number(v) or v < 0 for v in s)
                for s in factors
            )
        ):
            raise ValueError("each incoming edge requires finite nonnegative output scales")
        parents = tuple(logical[p] for p in node.parents)
        if not parents:
            edges.append(())
            logical.append(len(nodes))
            nodes.append(node)
            continue
        function = node.function
        if isinstance(function, FrozenParentFunction):
            if len(function.children) != len(parents) or any(
                child.input_width != equations[parent].function.output_width
                for child, parent in zip(function.children, node.parents, strict=True)
            ):
                raise ValueError("edge mappings must align with individual parent spans")
            children = function.children
        elif len(parents) == 1:
            children = (function,)
        else:
            raise ValueError("multiple parents require explicit per-parent mappings")
        member_nodes: list[int] = []
        if isinstance(function, FrozenParentFunction) and function.joint is not None:
            member_nodes.append(len(nodes))
            nodes.append(FunctionalCausalNode(parents, function.joint))
        edge_indices: list[int] = []
        for parent, child, scale in zip(parents, children, factors, strict=True):
            edge_indices.append(len(nodes))
            member_nodes.append(len(nodes))
            nodes.append(FunctionalCausalNode((parent,), child, noise_scale=scale))
        identity = FrozenLinearFunction(
            tuple(tuple(float(i == j) for j in range(width)) for i in range(width))
        )
        reduction = (
            FrozenParentFunction(
                tuple(identity for _ in member_nodes),
                function.aggregation,
                weights=function.weights,
                reducer=function.reducer,
            )
            if isinstance(function, FrozenParentFunction)
            else identity
        )
        edges.append(tuple(edge_indices))
        logical.append(len(nodes))
        nodes.append(replace(node, parents=tuple(member_nodes), function=reduction))
    runtime: EdgeSource
    if isinstance(source, ConvertedCausalRecipe):
        converted = [ConvertedCausalNode(n) for n in nodes]
        for old, new in enumerate(logical):
            converted[new] = replace(source.nodes[old], equation=nodes[new])
        runtime = replace(
            source,
            nodes=tuple(converted),
            observed=tuple(replace(ref, node=logical[ref.node]) for ref in source.observed),
            target=replace(source.target, node=logical[source.target.node]),
        )
    else:
        runtime = replace(
            source,
            nodes=tuple(nodes),
            observed=tuple((logical[n], c) for n, c in source.observed),
            target=tuple((logical[n], c) for n, c in source.target),
        )
    return EdgeInnovationExpansion(source, scales, runtime, tuple(logical), tuple(edges))
