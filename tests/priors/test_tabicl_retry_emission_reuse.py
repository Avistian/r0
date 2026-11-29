"""One retained raw realization per attempt, with validation on every emission."""

import importlib
import json
from pathlib import Path
from typing import Any

import pytest
import torch

from r0.modules import priors as p
from r0.modules.priors.lib.tabicl_retry_decoding import tabicl_retry_request_from_dict


@pytest.mark.parametrize("task_id", [4, 7])
def test_emission_reuses_validated_selected_table(task_id: int, monkeypatch: pytest.MonkeyPatch):
    config = json.loads(Path("configs/generation/tabicl-retried-mix-cpu.json").read_text())
    controls = json.loads(config["construction"]["controls_json"])
    request = tabicl_retry_request_from_dict(
        controls["request"], limits=p.CausalLimits(working_bytes=1024**3)
    )
    recipe = p.sample_tabicl_retried_source(request, task_id=task_id, episode_seed=33)
    records = importlib.import_module("r0.modules.priors.lib.tabicl_retry_records")
    output = importlib.import_module("r0.modules.priors.lib.tabicl_retry_output")
    original = records.generate_source_inner
    calls: list[int] = []

    def counted(*args: Any, **kwargs: Any):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(records, "generate_source_inner", counted)
    if hasattr(output, "generate_source_inner"):
        monkeypatch.setattr(output, "generate_source_inner", counted)
    first = p.generate_task(recipe, seed=33, task_id=task_id)
    assert len(calls) == len(recipe.attempts)
    calls.clear()
    second = p.generate_task(recipe, seed=33, task_id=task_id)
    assert len(calls) == len(recipe.attempts)
    assert first.recipe_json == second.recipe_json
    assert first.mechanism_json == second.mechanism_json
    assert torch.equal(first.inputs, second.inputs)
    assert torch.equal(first.targets, second.targets)
    first.inputs[0, 0] += 1
    assert not torch.equal(first.inputs, second.inputs)
    # Never cache validation across calls, including mutable-frozen tampering.
    object.__setattr__(recipe.attempts[-1].postprocess, "version", "corrupted")
    with pytest.raises(ValueError, match="postprocess input identity"):
        p.generate_task(recipe, seed=33, task_id=task_id)
    object.__setattr__(recipe.attempts[-1].postprocess, "version", "tabicl-postprocess-v1")
    object.__setattr__(recipe.request.source, "max_classes", 0)
    with pytest.raises(ValueError, match="shared shape/classes"):
        p.generate_task(recipe, seed=33, task_id=task_id)
