"""Task-addressed environment-count/operator mixture preserves the specified discrete law."""

import json
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pytest
import torch
from test_reweighted_environment import source

from r0.modules import priors as p


def recipe():
    base = source("regression")
    hard = p.CausalInterventionRecipe(
        base, (p.HardIntervention(0, channels=(0,), values=(2.0,)),), mode="population"
    )
    soft = p.CausalInterventionRecipe(
        base,
        (p.SoftIntervention(0, function=p.FrozenLinearFunction(((2.0,),))),),
        mode="population",
    )
    operators = tuple(
        p.EnvironmentWeightPlan(method=m, pool_rows=64)
        for m in ("label", "covariate", "conditional")
    ) + (hard, soft)
    return p.EnvironmentMixtureRecipe(base, operators)


def test_source_count_and_operator_law_matches_independent_draws_and_replays():
    config = recipe()
    observed: set[int] = set()
    for task_id in range(8):
        rng = np.random.default_rng(np.random.SeedSequence([7, task_id, 0x54414646, 1]))
        single = float(rng.random()) < 0.5
        count = 1 if single else int(rng.integers(2, 5))
        choices = [] if single else list(map(int, rng.integers(5, size=count - 1)))
        task = p.generate_task(config, seed=7, task_id=task_id)
        card = json.loads(task.mechanism_json)
        assert card["environment_count"] == count
        assert card["operator_indices"] == choices
        observed.add(count)
        expected = p.generate_task(
            p.EnvironmentAssemblyRecipe(config.base, tuple(config.operators[i] for i in choices)),
            seed=7,
            task_id=task_id,
        )
        assert torch.equal(task.inputs, expected.inputs)
        assert torch.equal(task.targets, expected.targets)
    assert 1 in observed
    assert len(observed) > 1
    decoded = p.recipe_from_dict(json.loads(json.dumps(asdict(config))))
    assert decoded == config


def test_environment_mixture_saved_online_resume_and_inspection(tmp_path: Path):
    from r0.modules import generation as g

    request = g.RunRequest(recipe(), seed=7, count=4, max_seconds=30, max_bytes=16_000_000)
    assert g.run_generation(request, tmp_path).completed == 4
    with g.OnlineDatasetStream(request, workers=1) as stream:
        for path in sorted(tmp_path.rglob("data-*.zip")):
            for saved in g.load_group(path):
                item = next(stream)
                assert torch.equal(saved.inputs, item.task.inputs)
                assert saved.recipe_json == item.task.recipe_json
                trace = p.explain_generation(saved, (0, 3))
                assert trace["target_max_error"] == 0
                assert (
                    trace["environment_count"]
                    == json.loads(saved.mechanism_json)["environment_count"]
                )
                stream.acknowledge(item.task_id, used_for_training=False)
        assert stream.state_dict()["trained"] == 0
    assert g.run_generation(request, tmp_path).attempted == 0


def test_mixture_refuses_wrong_operator_order_and_tampered_receipt():
    controls = recipe()
    with pytest.raises(ValueError, match="order"):
        replace(
            controls,
            operators=(controls.operators[1], controls.operators[0], *controls.operators[2:]),
        )
    task = p.generate_task(controls, seed=7, task_id=1)
    card = json.loads(task.mechanism_json)
    card["single_probability"] = 0.9
    with pytest.raises(ValueError, match="replay"):
        p.explain_generation(replace(task, mechanism_json=json.dumps(card)), (0,))
