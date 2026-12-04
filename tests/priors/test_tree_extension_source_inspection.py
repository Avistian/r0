"""Source replay exposes real soft branches without changing historical receipts."""

import hashlib
import json
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pytest
import torch
from numpy.typing import NDArray

from r0.modules import priors as p
from r0.modules.priors.lib.tree_extension_sampling import SampledSplitStreamTreeExtension
from r0.modules.priors.lib.tree_extension_source_inspection import inspect_sampled_tree_source


@pytest.mark.parametrize(
    ("family", "split", "digest"),
    [
        ("soft", False, "878d29cb52eb3d1fdff56acefd54052abca18ca58bc9fe9898bb4f2814632ee8"),
        ("soft", True, "a94c0d8cec218cf6b29ecbaf9cb04d27448d92363bf6823af814e88658314747"),
        ("soft-pruned", False, "17ff09152138a84414695a7000b7a9d29321c6b94a2fc152cb7ebcd3e5b4f198"),
        ("soft-pruned", True, "76735f147d994a326dd6d15aa1a89c22833bb034bd40bce4dee9fd251677d450"),
    ],
)
def test_source_replay_preserves_legacy_receipt_and_soft_predictions(
    family: str, split: bool, digest: str
) -> None:
    request = p.TreeExtensionRequest(
        p.LinearRecipe(rows=16, context_rows=8, features=2, signal_features=2, active_features=2),
        families=(family,),
        min_depth=3,
        max_depth=3,
    )
    rng, leaf_rng = np.random.default_rng(29), np.random.default_rng(71)
    sampled = p.sample_tree_extension(request, rng=rng, leaf_rng=leaf_rng if split else None)
    # Preserve the historical fixture digest, not a platform-specific hash of exp().
    fixture = Path(__file__).parents[1] / "fixtures" / "soft_tree_legacy"
    wire = (fixture / f"{family}-{str(split).lower()}.json").read_text().strip()
    assert hashlib.sha256(wire.encode()).hexdigest() == digest
    expected = json.loads(wire)
    actual = json.loads(json.dumps(asdict(sampled)))
    expected_blocks = expected["recipe"]["network"]["blocks"]
    actual_blocks = actual["recipe"]["network"]["blocks"]
    assert len(actual_blocks) == len(expected_blocks)
    for observed, historical in zip(actual_blocks, expected_blocks, strict=True):
        if historical["gate"] is not None:
            # exp/log implementations can differ by a few ULPs across CPU builds.
            # Only derived gate coefficients get tolerance; topology, model leaves,
            # requests, RNG snapshots and every other receipt field remain exact.
            for field in ("matrix", "bias"):
                np.testing.assert_allclose(
                    observed["gate"].pop(field),
                    historical["gate"].pop(field),
                    rtol=1e-14,
                    atol=0,
                )
    assert actual == expected
    before = json.dumps([rng.bit_generator.state, leaf_rng.bit_generator.state], sort_keys=True)
    source = inspect_sampled_tree_source(sampled)
    assert type(source) is tuple
    assert source == inspect_sampled_tree_source(sampled)
    assert (
        json.dumps([rng.bit_generator.state, leaf_rng.bit_generator.state], sort_keys=True)
        == before
    )
    x = np.array([[-2.0, 1.0], [0.0, 0.0], [3.0, -1.0]])

    def value(index: int) -> NDArray[np.float64]:
        node = source[index]
        if isinstance(node, p.SoftTreeBranch):
            gate = 1 / (1 + np.exp(-(x @ node.weights - node.threshold) / node.temperature))
            return (1 - gate[:, None]) * value(node.left) + gate[:, None] * value(node.right)
        result = x @ np.asarray(node.matrix).T + node.bias
        if node.activation.kind == "sin":
            return np.sin(result)
        if node.activation.kind == "tanh":
            return np.tanh(result)
        assert node.activation.kind == "identity"
        return result

    assert isinstance(sampled.recipe, p.NetworkRecipe)
    np.testing.assert_allclose(
        value(0),
        p.evaluate_frozen_function(sampled.recipe.function, torch.tensor(x)).numpy(),
        rtol=1e-12,
        atol=1e-12,
    )


@pytest.mark.parametrize("split", [False, True])
def test_source_replay_rejects_mutated_receipts(split: bool) -> None:
    request = p.TreeExtensionRequest(
        p.LinearRecipe(rows=16, context_rows=8, features=2, signal_features=2, active_features=2),
        families=("soft",),
        min_depth=1,
        max_depth=3,
    )
    sampled = p.sample_tree_extension(
        request,
        rng=np.random.default_rng(29),
        leaf_rng=np.random.default_rng(71) if split else None,
    )
    altered = [
        replace(sampled, final=sampled.initial),
        replace(sampled, depth=1 if sampled.depth != 1 else 2),
        replace(sampled, request=replace(request, coefficient_scale=0.25)),
    ]
    if split:
        assert isinstance(sampled, SampledSplitStreamTreeExtension)
        altered.append(replace(sampled, leaf_final=sampled.leaf_initial))
    for receipt in altered:
        with pytest.raises(ValueError, match="replay"):
            inspect_sampled_tree_source(receipt)


def test_source_replay_rejects_hard_receipt() -> None:
    request = p.TreeExtensionRequest(
        p.LinearRecipe(rows=16, context_rows=8, features=2, signal_features=2, active_features=2),
        families=("hard",),
    )
    with pytest.raises(ValueError, match="soft"):
        inspect_sampled_tree_source(p.sample_tree_extension(request, rng=np.random.default_rng(29)))
