"""Literal edge-before-reduction oracles, distinct from post-reduction noise."""

from dataclasses import asdict, replace

import numpy as np
import pytest
import torch

from r0.modules import priors as p
from r0.modules.priors.lib.edge_innovation_expansion import expand_edge_innovations
from r0.modules.priors.lib.functional_causal_evaluation import functional_values


def source(aggregation: str, joint: bool = False) -> p.FunctionalCausalRecipe:
    root = p.FunctionalCausalNode(
        (),
        p.FrozenTreeFunction(1, ((0,),), ((0.0,),), (((2.0,), (2.0,)),)),
        root=p.JointRootBase("gaussian", 1),
    )
    child = p.FunctionalCausalNode(
        (0, 1),
        p.FrozenParentFunction(
            (p.FrozenLinearFunction(((3.0,),)), p.FrozenLinearFunction(((-2.0,),))),
            aggregation,
            joint=p.FrozenLinearFunction(((1.0, 1.0),)) if joint else None,
            weights=((0.2, 0.3, 0.5) if joint else (0.25, 0.75))
            if aggregation == "weighted"
            else (),
            reducer=p.FrozenMLPFunction(
                (p.FrozenLinearFunction(((1.0, 2.0, 3.0) if joint else (2.0, 3.0),)),)
            )
            if aggregation == "mlp"
            else None,
        ),
    )
    return p.FunctionalCausalRecipe(
        p.LinearRecipe(rows=16, context_rows=8, features=1, signal_features=1, active_features=1),
        (root, root, child),
        ((0, 0),),
        ((2, 0),),
    )


@pytest.mark.parametrize(
    "aggregation", ["sum", "product", "mean", "max", "logsumexp", "weighted", "mlp"]
)
@pytest.mark.parametrize("joint", [False, True])
def test_independent_edge_values_precede_reducer_and_replay(aggregation: str, joint: bool):
    expansion = expand_edge_innovations(source(aggregation, joint), ((), (), ((0.5,), (2.0,))))
    final = 5 if joint else 4
    first_edge = 3 if joint else 2
    assert expansion.logical_nodes == (0, 1, final)
    assert expansion.edge_nodes == ((), (), (first_edge, first_edge + 1))
    assert isinstance(expansion.runtime, p.FunctionalCausalRecipe)
    values = functional_values(
        expansion.runtime, lambda *keys: np.random.default_rng(19 + 100 * int(keys[1])), "cpu"
    )
    first = torch.tensor(
        np.random.default_rng(19 + 100 * first_edge).normal(size=(16, 1)), dtype=torch.float64
    )
    second = torch.tensor(
        np.random.default_rng(19 + 100 * (first_edge + 1)).normal(size=(16, 1)), dtype=torch.float64
    )
    assert not torch.equal(first, second)
    left, right = 6 + 0.5 * first, -4 + 2 * second
    torch.testing.assert_close(values[first_edge], left)
    torch.testing.assert_close(values[first_edge + 1], right)
    members = torch.cat(([torch.full_like(left, 4.0)] if joint else []) + [left, right], dim=1)
    weights = members.new_tensor((0.2, 0.3, 0.5) if joint else (0.25, 0.75))
    neural = members.new_tensor((1.0, 2.0, 3.0) if joint else (2.0, 3.0))
    expected = {
        "sum": members.sum(1),
        "product": members.prod(1),
        "mean": members.mean(1),
        "max": members.max(1).values,
        "logsumexp": torch.logsumexp(members, 1),
        "weighted": members @ weights,
        "mlp": members @ neural,
    }[aggregation]
    torch.testing.assert_close(values[final][:, 0], expected)
    restored = p.recipe_from_dict(asdict(expansion.runtime))
    assert restored == expansion.runtime
    task = p.generate_task(restored, seed=17, task_id=9)
    assert p.explain_generation(task, [15, 0, 15])["rows"] == [15, 0, 15]


def test_edge_expansion_rejects_bad_scales_and_node_cap():
    original = source("max")
    for factors in (((), (), ((-1.0,), (1.0,))), ((), (), ((True,), (1.0,)))):
        with pytest.raises(ValueError, match="scales"):
            expand_edge_innovations(original, factors)
    limited = replace(original, limits=replace(original.limits, nodes=3))
    with pytest.raises(ValueError, match="node count"):
        expand_edge_innovations(limited, ((), (), ((1.0,), (1.0,))))
