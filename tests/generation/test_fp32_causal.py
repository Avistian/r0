"""FP32 causal generation and replay on sampled DAGs and authored roots."""

import json
from dataclasses import replace

import numpy as np
import pytest
import torch

from r0.modules import generation as g
from r0.modules import priors as p


def test_fp32_root_calibration_and_replay() -> None:
    root = p.RootInputCausalNode(
        bias=(0.5, 0.75),
        root_scale=(2.0, -1.0),
        noise_scale=(0.25, 0.5),
        root_exogenous=p.ExogenousDistribution(geometry="ball"),
        exogenous=p.ExogenousDistribution(
            inputs=p.InputDistribution(distribution="student_t", df=5),
            factor=((1.0, 0.5), (0.25, 1.0)),
        ),
    )
    recipe = p.CausalRecipe(
        task=p.LinearRecipe(
            version="linear-fp32-v1",
            noise_ratio=0.25,
            features=1,
            signal_features=1,
            active_features=1,
        ),
        nodes=(root,),
        observed=((0, 0),),
        target=((0, 1),),
        normalize=True,
        version="causal-v2",
    )
    task = p.generate_task(recipe, seed=367, task_id=5)
    assert task.inputs.dtype == task.scores.dtype == task.targets.dtype == torch.float32
    restored = p.recipe_from_dict(json.loads(task.recipe_json)["recipe"])
    replay = p.generate_task(restored, seed=367, task_id=5)
    assert torch.equal(task.inputs, replay.inputs)
    assert torch.equal(task.targets, replay.targets)
    trace = p.explain_generation(task, [2, 9])
    assert trace["target_max_error"] == 0


@pytest.mark.parametrize("family", ["forward", "layered", "redirection"])
def test_causal_family_fp32_dag_and_innovations(family: str) -> None:
    entry = g.production_family_components()[f"causal/{family}"]
    request = g.dataset_family_request(
        task=p.LinearRecipe(version="linear-fp32-v1", task_type="multiclass", classes=3),
        shape=p.TabICLShapeOptions(
            min_features=8, max_features=8, max_seq_len=128, min_train_size=0.5, max_train_size=0.5
        ),
        mechanism=entry["mechanism"],
        seed=173,
        count=1,
        causal_limits=p.CausalLimits(**entry["causal_limits"]),
    )
    task = g.generate_requested_task(request, 0).task
    assert task.inputs.dtype == task.scores.dtype == torch.float32
    assert task.probabilities is not None
    assert task.probabilities.dtype == torch.float32
    assert task.targets.dtype == torch.long
    card = json.loads(task.mechanism_json)
    for node in card["nodes"]:
        for name in ("weights", "bias"):
            assert np.asarray(node[name], dtype=np.float32).tolist() == node[name]
    replay = g.generate_requested_task(request, 0).task
    assert torch.equal(task.inputs, replay.inputs)
    assert torch.equal(task.scores, replay.scores)
    assert torch.equal(task.targets, replay.targets)
    trace = p.explain_generation(task, list(range(7)))
    assert trace["signal_max_error"] < 1e-5
    assert trace["target_max_error"] == 0
    corrupted = replace(task, scores=task.scores + 0.1)
    with pytest.raises(ValueError, match="reconstructed signal differs"):
        p.explain_generation(corrupted, list(range(7)))
