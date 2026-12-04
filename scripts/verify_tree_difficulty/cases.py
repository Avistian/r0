"""Matched two-feature rows with bounded tree budgets and declared controls."""

from dataclasses import asdict

import numpy as np
import torch

from r0.modules import priors as p

FAMILIES = ("easy-linear", "oblivious-xor", "direct", "oblivious", "fitted", "pure-noise")


def construct(family, seed):
    rng = np.random.default_rng(seed)
    metadata = {"family": family, "seed": seed, "source_equivalence": "NOT_VERIFIED"}
    if family in ("easy-linear", "pure-noise"):
        function = p.FrozenLinearFunction(((1.0 if family == "easy-linear" else 0.0, 0.0),))
    elif family in ("oblivious", "oblivious-xor"):
        leaves = (-1.0, 1.0, 1.0, -1.0) if family == "oblivious-xor" else tuple(rng.normal(size=4))
        thresholds = (
            (0.0, 0.0)
            if family == "oblivious-xor"
            else tuple(float(v) for v in rng.uniform(-1, 1, size=2))
        )
        function = p.FrozenTreeFunction(
            2, ((0, 1),), (thresholds,), (tuple((float(v),) for v in leaves),)
        )
        metadata.update({"requested_depth": 2, "realized_depth": 2, "leaves": 4})
    elif family == "direct":
        sampled = p.sample_recursive_forest(
            p.RecursiveForestPlan(
                input_width=2, intervals=((-2.0, 2.0),) * 2, estimators=1, min_depth=2, max_depth=2
            ),
            rng=rng,
        )
        function = p.FrozenRecursiveForestFunction(sampled)
        metadata.update({"requested_depth": 2, "realized_depth": 2, "leaves": 4})
    else:
        fit = p.fit_fitted_tree(
            p.FittedTreePlan(input_width=2, rows=128, depth=2, estimators=1, splitter="best"),
            input_rng=np.random.default_rng([seed, 1]),
            target_rng=np.random.default_rng([seed, 2]),
            backend_rng=np.random.default_rng([seed, 3]),
        )
        function = fit.function
        metadata["fit_receipt"] = asdict(fit)
        table = function.outputs[0].trees[0]
        metadata.update(
            {
                "requested_depth": 2,
                "realized_depth": table.max_depth,
                "leaves": sum(v < 0 for v in table.features),
            }
        )
    recipe = p.FunctionalCausalRecipe(
        p.LinearRecipe(
            rows=576, context_rows=512, features=2, signal_features=2, active_features=2
        ),
        (
            p.FunctionalCausalNode(
                (), p.FrozenLinearFunction(((1.0, 0.0), (0.0, 1.0))), p.JointRootBase("gaussian", 2)
            ),
            p.FunctionalCausalNode(
                (0,), function, noise_scale=(1.0,) if family == "pure-noise" else ()
            ),
        ),
        ((0, 0), (0, 1)),
        ((1, 0),),
    )
    task = p.generate_task(recipe, seed=seed, task_id=29)
    grid = torch.tensor(
        [(float(x), float(y)) for y in np.linspace(-2, 2, 33) for x in np.linspace(-2, 2, 33)],
        dtype=torch.float64,
    )
    response = p.evaluate_frozen_function(function, grid).flatten()
    metadata["function"] = asdict(function)
    return task, metadata, grid, response
