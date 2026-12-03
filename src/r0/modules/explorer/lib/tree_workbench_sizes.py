"""Bound retained diagram geometry before building node and path responses."""

from typing import Any

from r0.modules import priors as p
from r0.modules.priors.lib.xgboost_vector import FrozenXGBoostVector


def admit_tree_diagrams(trees: int, nodes: int, limits: p.CausalLimits) -> None:
    if trees > 64 or nodes > min(4096, limits.nodes) or nodes * 1024 > limits.working_bytes:
        raise ValueError("tree workbench diagram exceeds 64 trees, caller node or response limits")


def recursive_tree_size(source: Any) -> tuple[int, int]:
    forests = source.forests if isinstance(source, p.SampledRecursiveForest) else (source,)
    trees = [tree for forest in forests for tree in forest.trees]
    return len(trees), sum(len(tree.nodes) for tree in trees)


def tree_function_size(function: Any) -> tuple[int, int]:
    if isinstance(function, p.FrozenRecursiveForestFunction):
        return recursive_tree_size(function.source)
    if isinstance(function, p.FrozenTreeFunction):
        return len(function.features), sum(2 ** (len(row) + 1) - 1 for row in function.features)
    if isinstance(function, FrozenXGBoostVector):
        return len(function.trees), sum(len(tree.features) for tree in function.trees)
    return (
        sum(len(output.trees) for output in function.outputs),
        sum(len(tree.features) for output in function.outputs for tree in output.trees),
    )
