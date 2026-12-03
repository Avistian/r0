"""Literal hand calculations calibrate the independent portfolio interpreter."""

from dataclasses import asdict

import numpy as np
from oracle import affine, compare, inspect

from r0.modules import priors as p


def controls() -> dict:
    rows = np.array([[-1.0], [0.0], [1.0]])
    activation = asdict(p.NetworkAffine(((2.0,),), (1.0,)))
    np.testing.assert_array_equal(affine(activation, rows), [[-1.0], [1.0], [3.0]])
    task = p.LinearRecipe(rows=16, context_rows=8, features=1, signal_features=1, active_features=1)
    models = (p.NetworkAffine(((0.0,),), (-2.0,)), p.NetworkAffine(((0.0,),), (3.0,)))
    tree = p.RecursiveTree(
        (
            p.RecursiveTreeNode(0, 0.25, (-1.0, 1.0), 0, 1, 2),
            p.RecursiveTreeNode(0, -1.0, (-1.0, 0.25), 1, value=(0.0,)),
            p.RecursiveTreeNode(0, 1.0, (0.25, 1.0), 1, value=(0.0,)),
        )
    )
    hard = p.model_leaf_tree_recipe(task, ((1.0,),), tree, models)
    answers, metrics = inspect(asdict(hard), np.array([[0.24], [0.25], [0.26]]))
    np.testing.assert_array_equal(answers, [[-2.0], [-2.0], [3.0]])
    assert metrics["paths_or_masses"] == [[0, 1], [0, 1], [0, 2]]
    soft = p.NetworkRecipe(
        task, p.compile_soft_tree(1, (p.SoftTreeBranch((1.0,), 0.0, 1, 2, 1.0), *models))
    )
    smooth, mass = inspect(asdict(soft), np.array([[0.0]]))
    np.testing.assert_array_equal(smooth, [[0.5]])
    np.testing.assert_array_equal(mass["paths_or_masses"], [[0.5, 0.5]])
    pair = compare(np.array([[0.0], [1.0], [2.0]]), np.array([[2.0], [1.0], [0.0]]), "regression")
    assert pair["pearson"] == -1.0
    return {
        "linear": [-1, 1, 3],
        "hard": answers.tolist(),
        "hard_paths": metrics["paths_or_masses"],
        "soft_at_tie": smooth.tolist(),
        "soft_masses": mass["paths_or_masses"],
        "opposite_correlation": pair,
        "status": "PASS",
    }
