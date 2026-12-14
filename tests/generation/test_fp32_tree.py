"""Public request and retained-recipe replay for versioned tree populations."""

import json

import numpy as np
import pytest
import torch

from r0.modules import generation as g
from r0.modules import priors as p
from r0.modules.episodes import TaskType


@pytest.mark.parametrize(
    "family", ["hard", "soft", "hard-pruned", "soft-pruned", "ensemble", "direct-forest"]
)
@pytest.mark.parametrize(("kind", "classes"), [("regression", 0), ("binary", 2), ("multiclass", 3)])
def test_fp32_tree_generation(family: str, kind: TaskType, classes: int) -> None:
    entry = g.production_family_components()[f"tree/{family}"]
    request = g.dataset_family_request(
        task=p.LinearRecipe(version="linear-fp32-v1", task_type=kind, classes=classes),
        shape=p.TabICLShapeOptions(
            min_features=8, max_features=8, max_seq_len=32, min_train_size=0.5, max_train_size=0.5
        ),
        mechanism=entry["mechanism"],
        causal_limits=p.CausalLimits(**entry["causal_limits"]),
        seed=173,
        count=1,
    )
    task = g.generate_requested_task(request, 0).task
    assert task.inputs.dtype == task.scores.dtype == torch.float32
    assert task.targets.dtype == (torch.long if classes else torch.float32)
    retained = json.loads(task.recipe_json)["recipe"]
    if family == "direct-forest":
        assert retained["request"]["plan"]["version"] == "recursive-forest-plan-fp32-v1"
        for record in retained["population"]["raw_draws"] + retained["forest"]["raw"]:
            assert record["dtype"] in ("<f4", "<i8")
    else:

        def check_float32(token: str) -> float:
            value = float(token)
            assert float(np.float32(value)) == value
            return value

        json.loads(json.dumps(retained), parse_float=check_float32)
    restored = p.recipe_from_dict(retained, limits=request.causal_limits)
    replay = p.generate_task(restored, seed=173, task_id=0)
    assert torch.equal(task.inputs, replay.inputs)
    assert torch.equal(task.scores, replay.scores)
    assert torch.equal(task.targets, replay.targets)
    assert g.explain_requested_task(request, task, [0])["nodes"]
