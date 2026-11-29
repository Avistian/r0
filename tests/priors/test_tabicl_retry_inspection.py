"""Public graph inspection distinguishes original-row readouts from emitted columns."""

import builtins
from dataclasses import replace
from typing import Any

import numpy as np
import pytest

from r0.modules import priors as p
from r0.modules.priors.lib.causal_limits import CausalLimits
from r0.modules.priors.lib.tabicl_addressed_source_output import generate_source_inner
from r0.modules.priors.lib.tabicl_addressing import TabICLAddressing
from r0.modules.priors.lib.tabicl_retry_addressing import retry_mechanism_address
from r0.modules.priors.lib.tabicl_retry_request import TabICLRetryRequest
from r0.modules.priors.lib.tabicl_retry_sampling import sample_tabicl_retried_source
from r0.modules.priors.lib.tabicl_shape_options import TabICLShapeOptions
from r0.modules.priors.lib.tabicl_source_request import TabICLSourceRequest


@pytest.mark.parametrize(
    ("family", "causal", "classes", "context", "task_id"),
    [
        ("mlp", True, 2, 2, 3),
        ("mlp", False, 0, 8, 3),
        ("tree", True, 2, 8, 5),
        ("mlp", True, 2, 1, 3),
    ],
)
def test_public_explain_retained_row_and_column_mapping(
    family: str,
    causal: bool,
    classes: int,
    context: int,
    task_id: int,
    monkeypatch: pytest.MonkeyPatch,
):
    cap = CausalLimits(working_bytes=1024**3) if family == "tree" else CausalLimits()
    request = TabICLRetryRequest(
        TabICLSourceRequest(
            TabICLAddressing(0, 7, 3, 2),
            TabICLShapeOptions(
                min_features=2,
                max_features=4,
                min_seq_len=None,
                max_seq_len=16,
                min_train_size=context,
                max_train_size=context + 1,
            ),
            max_classes=classes,
            mechanism_policy=family,
            is_causal=causal,
            limits=cap,
        ),
        max_attempts=2,
    )
    recipe = sample_tabicl_retried_source(request, task_id=task_id, episode_seed=33)
    task = p.generate_task(recipe, seed=33, task_id=task_id)
    selected = recipe.attempts[-1]
    address = retry_mechanism_address(recipe.address, len(recipe.attempts) - 1)
    raw = generate_source_inner(selected.inner, seed=address.episode_seed, task_id=task_id)
    rows = [15, 0, 15, 4]
    expected_rows = [selected.postprocess.row_permutation[i] for i in rows]
    original = builtins.__import__

    def guarded(name: str, *args: Any, **kwargs: Any):
        if name.startswith(("sklearn", "xgboost")):
            raise AssertionError("inspection attempted backend import")
        return original(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded)
    trace = p.explain_generation(task, rows, limits=cap)
    assert trace["rows"] == rows
    assert trace["raw_rows"] == expected_rows
    assert trace["episode_id"] == task.episode_id
    assert trace["accepted"] is recipe.accepted
    assert trace["exhausted"] is recipe.exhausted
    assert trace["signal_max_error"] == trace["target_max_error"] == 0
    nodes = {node["id"]: node for node in trace["nodes"]}
    assert len(nodes) == len(trace["nodes"])
    np.testing.assert_array_equal(nodes["raw-inputs"]["values"], raw.inputs[expected_rows].numpy())
    np.testing.assert_array_equal(nodes["inputs"]["values"], task.inputs[rows].numpy())
    np.testing.assert_array_equal(nodes["postprocess"]["values"], task.inputs[rows].numpy())
    np.testing.assert_array_equal(
        np.asarray(nodes["target"]["values"])[:, 0], task.targets[rows].numpy()
    )
    assert nodes["inputs"]["parents"] == ["postprocess"]
    assert nodes["postprocess"]["parents"] == ["raw-inputs", "raw-target"]
    assert all(parent in nodes for node in trace["nodes"] for parent in node["parents"])
    if context == 2:
        assert len(recipe.attempts) == 2
        assert expected_rows != rows
        assert len(selected.postprocess.attempted_permutations) == 7
        assert recipe.accepted
    if context == 1:
        assert recipe.exhausted
    changed_targets = (task.targets + 1) % classes if classes else task.targets + 1
    with pytest.raises(ValueError, match="tensors"):
        p.explain_generation(replace(task, targets=changed_targets), rows, limits=cap)
    with pytest.raises(ValueError, match="tensors"):
        p.explain_generation(replace(task, inputs=task.inputs + 0.25), rows, limits=cap)
