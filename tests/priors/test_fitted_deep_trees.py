"""Deep fitted trees retain bounded tables and route past the old depth-eight cap."""

import json
from dataclasses import asdict, replace
from typing import Any

import numpy as np
import pytest
import torch
from sklearn.tree import DecisionTreeRegressor  # pyright: ignore[reportMissingTypeStubs]

from r0.modules import priors as p
from r0.modules.priors.lib.fitted_fit_validation import validate_backend_fit
from r0.modules.priors.lib.fitted_tree_decoding import decode_fitted_tree
from r0.modules.priors.lib.fitted_tree_evaluation import evaluate_fitted_tree
from r0.modules.priors.lib.fitted_tree_records import (
    FittedSplitTable,
    FittedTreeOutput,
    FrozenFittedTreeFunction,
)


def test_depth25_fit_reopens_and_matches_backend_on_fresh_inputs() -> None:
    plan = p.FittedTreePlan(rows=1024, depth=25, input_width=4, splitter="best")
    fit = p.fit_fitted_tree(
        plan,
        input_rng=np.random.default_rng(51),
        target_rng=np.random.default_rng(52),
        backend_rng=np.random.default_rng(53),
    )
    model: Any = DecisionTreeRegressor(**json.loads(fit.backend_parameters[0]))
    model.fit(np.asarray(fit.inputs), np.asarray(fit.targets)[:, 0])
    assert model.get_depth() > 8
    assert model.tree_.node_count > 511
    assert model.tree_.node_count <= 2 * plan.rows - 1
    reopened = decode_fitted_tree(json.loads(json.dumps(asdict(fit.function))))
    inputs = np.random.default_rng(90).normal(size=(128, 4))
    actual = evaluate_fitted_tree(reopened, torch.tensor(inputs, dtype=torch.float64)).numpy()[:, 0]
    np.testing.assert_array_equal(actual, model.predict(inputs))
    with pytest.raises(ValueError, match="fitting-row/depth bound"):
        validate_backend_fit(
            replace(plan, rows=32),
            fit.function,
            fit.backend_seeds,
            fit.backend_parameters,
            fit.targets[:32],
        )


def test_deep_plan_bounds_depend_on_fitting_rows() -> None:
    plan = p.FittedTreePlan(rows=32, depth=25)
    assert plan.nodes_per_tree_bound == 63
    plan.admit(p.CausalLimits(parameters=10000))
    with pytest.raises(ValueError, match="envelope"):
        p.FittedTreePlan(depth=26)


def test_exact_depth25_chain_routes_to_terminal_leaf_and_rejects26() -> None:
    for depth in (25, 26):
        size = 2 * depth + 1
        branch = tuple(i % 2 == 0 and i < size - 1 for i in range(size))
        fields: dict[str, Any] = dict(
            features=tuple(0 if b else -2 for b in branch),
            thresholds=tuple(float(i // 2) for i in range(size)),
            left=tuple(i + 1 if b else -1 for i, b in enumerate(branch)),
            right=tuple(i + 2 if b else -1 for i, b in enumerate(branch)),
            values=tuple((float(i),) for i in range(size)),
        )
        if depth == 26:
            with pytest.raises(ValueError, match="depth at most 25"):
                FittedSplitTable(**fields)
        else:
            table = FittedSplitTable(**fields)
            assert table.max_depth == 25
            function = FrozenFittedTreeFunction(1, (FittedTreeOutput((table,), "mean"),))
            actual = evaluate_fitted_tree(
                function, torch.tensor([[-100.0], [100.0]], dtype=torch.float64)
            )
            torch.testing.assert_close(
                actual, torch.tensor([[1.0], [50.0]], dtype=torch.float64), rtol=0, atol=0
            )
