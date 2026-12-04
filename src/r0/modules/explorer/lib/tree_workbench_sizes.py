"""Bound retained diagram geometry before building node and path responses."""

from typing import Any

from r0.modules import priors as p
from r0.modules.priors.lib.xgboost_vector import FrozenXGBoostVector


def admit_tree_diagrams(trees: int, nodes: int, limits: p.CausalLimits) -> None:
    if trees > 64:
        raise ValueError(
            f"tree workbench has {trees} selected trees; limit is 64; select fewer original rows"
        )
    if nodes > min(4096, limits.nodes):
        raise ValueError(
            f"tree workbench has {nodes} selected nodes; caller node limit is "
            f"{min(4096, limits.nodes)} (hard maximum 4096)"
        )
    if nodes * 1024 > limits.working_bytes:
        raise ValueError("tree workbench selected nodes exceed caller working-byte limit")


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


def diagram_populations(source: Any, rows: list[int]) -> list[int] | None:
    """Large row-owned populations select only explicitly requested original owners."""
    if (
        isinstance(source, p.SampledRecursiveForest)
        and source.plan.lifecycle == "fresh-forest-per-row"
        and recursive_tree_size(source)[0] > 64
    ):
        return list(dict.fromkeys(rows))
    return None


def selected_recursive_size(source: Any, rows: list[int]) -> tuple[int, int]:
    populations = diagram_populations(source, rows)
    if populations is None:
        return recursive_tree_size(source)
    sizes = [recursive_tree_size(source.forests[row]) for row in populations]
    return sum(size[0] for size in sizes), sum(size[1] for size in sizes)


def selected_function_size(function: Any, rows: list[int]) -> tuple[int, int]:
    if isinstance(function, p.FrozenRecursiveForestFunction):
        return selected_recursive_size(function.source, rows)
    return tree_function_size(function)
