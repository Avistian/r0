"""Scalar row-owned leaf traversal and descendant algebra, independent of evaluators."""

import math
from typing import Any

import numpy as np

from r0.modules import priors as p


def forest_values(sample: p.SampledRecursiveForest, rows: Any) -> np.ndarray[Any, Any]:
    outputs = []
    for forest, row in zip(sample.forests, rows, strict=True):
        leaves = []
        for tree in forest.trees:
            index = 0
            while tree.nodes[index].left != -1:
                node = tree.nodes[index]
                index = node.left if float(row[node.feature]) <= node.threshold else node.right
            leaves.append(tree.nodes[index])
        if forest.classes:
            labels = [leaf.label for leaf in leaves]
            best = max(labels.count(label) for label in labels)
            outputs.append(next(label for label in labels if labels.count(label) == best))
        else:
            outputs.append(math.fsum(leaf.value[0] / len(leaves) for leaf in leaves))
    return np.asarray(outputs)


def graph_values(recipe: Any, multiplier: float = 3.0) -> np.ndarray[Any, Any]:
    if isinstance(recipe, p.RecursivePopulationGraph):
        binding = recipe.bindings[0]
        return multiplier * forest_values(binding.sample, binding.inputs)
    if isinstance(recipe, p.RecursivePopulationGraphIntervention):
        inputs = dict(recipe.inputs)[1]
        assert inputs is not None
        return multiplier * forest_values(recipe.samples[0], inputs)
    raise ValueError("unsupported conditional population graph oracle")
