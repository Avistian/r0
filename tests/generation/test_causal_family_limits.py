"""Caller budgets reach causal family sampling without changing admitted draws."""

from dataclasses import replace

import pytest
import torch

from r0.modules import generation as g
from r0.modules import priors as p


@pytest.mark.parametrize("family", ["forward", "layered", "redirection"])
def test_causal_family_honors_explicit_limits_and_preserves_draw(family: str) -> None:
    request = g.dataset_family_request(
        task=p.LinearRecipe(),
        shape=p.TabICLShapeOptions(
            min_features=3,
            max_features=3,
            max_seq_len=16,
            min_train_size=0.5,
            max_train_size=0.5,
        ),
        mechanism={"sampling": {"family": family, "profile": "causal-activated-v1"}},
        seed=17,
        count=1,
    )
    with pytest.raises(ValueError, match="node count limit"):
        g.generate_requested_task(replace(request, causal_limits=p.CausalLimits(nodes=1)), 0)

    default = g.generate_requested_task(request, 0).task
    explicit = g.generate_requested_task(replace(request, causal_limits=p.CausalLimits()), 0).task
    raised = g.generate_requested_task(
        replace(
            request, causal_limits=p.CausalLimits(parameters=8_000_000, working_bytes=8 * 1024**3)
        ),
        0,
    ).task
    assert default.recipe_json == explicit.recipe_json
    for actual in (explicit, raised):
        assert torch.equal(actual.inputs, default.inputs)
        assert torch.equal(actual.targets, default.targets)
        assert torch.equal(actual.scores, default.scores)
        assert torch.equal(actual.context_indices, default.context_indices)
        assert torch.equal(actual.query_indices, default.query_indices)
