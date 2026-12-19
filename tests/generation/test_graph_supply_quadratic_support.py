"""Audit repeated quadratic forms through generated scores and population bounds."""

import json

import pytest
import torch

from r0.modules import priors


@pytest.mark.parametrize("kind", ["cross", "linear", "reflected", "constant"])
def test_quadratic_support_reuse_preserves_sources_and_tail_orders(kind: str) -> None:
    root = priors.FunctionalCausalNode(
        (),
        priors.FrozenLinearFunction(((1.0, 0.0), (0.0, 1.0))),
        root=priors.JointRootBase("uniform", 2),
        noise_scale=(1.0, 1.0),
        exogenous=priors.ExogenousDistribution(priors.InputDistribution("student_t", df=4.0)),
    )

    # Both orientations, the last (constant) row and two identical supports
    # with different coefficients occur on a single node.
    table: dict[str, tuple[int, int, float, str | float, list[int]]] = {
        "cross": (0, 1, 2.0, 2.0, [0, 1]),
        "linear": (2, 1, 3.0, 4.0, [1]),
        "reflected": (1, 0, -3.0, 2.0, [0, 1]),
        "constant": (2, 2, 1.5, "all", []),
    }
    forms: list[tuple[tuple[float, ...], ...]] = []
    for row, col, value, _, _ in table.values():
        for coefficient in (1.0, value):
            forms.append(
                tuple(
                    tuple(float(coefficient) if i == row and j == col else 0.0 for j in range(3))
                    for i in range(3)
                )
            )
    child = priors.FunctionalCausalNode(
        (0,), priors.FrozenQuadraticFunction(2, (0, 1), tuple(forms))
    )
    recipe = priors.FunctionalCausalRecipe(
        priors.LinearRecipe(
            rows=16, features=2, signal_features=2, active_features=2, context_rows=8
        ),
        (root, child),
        ((0, 0), (0, 1)),
        ((1, 2 * list(table).index(kind) + 1),),
    )
    task = priors.generate_task(recipe, seed=3, task_id=4)
    card = json.loads(task.mechanism_json)
    i, j, c, order, active = table[kind]
    expected = torch.column_stack((task.inputs, torch.ones_like(task.inputs[:, 0])))
    torch.testing.assert_close(task.scores[:, 0], c * expected[:, i] * expected[:, j])
    assert card["active"] == active
    assert card["moment_contract"]["target_orders"] == [order]
