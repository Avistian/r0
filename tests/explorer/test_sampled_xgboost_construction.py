"""Actual sampled XGBoost plans and native models survive explorer archive replay."""

import copy
import json
from pathlib import Path

import pytest
import torch

from r0.modules import priors as p
from r0.modules.explorer import ExplorerSession
from r0.modules.explorer.lib.sampled_xgboost_examples import (
    sampled_xgboost_details,
    sampled_xgboost_examples,
)
from r0.modules.generation.lib.construction import construct_graph


@pytest.mark.parametrize("label", ["pinned", "r0"])
def test_sampled_xgboost_create_save_open_replay_retains_actual_fit(
    tmp_path: Path, label: str
) -> None:
    session = ExplorerSession(tmp_path)
    examples = session.request("construction_examples", {})["examples"]
    controls = next(value for name, value in examples.items() if f"({label} law)" in name)
    created = session.request(
        "construct", {"controls": controls, "construction_seed": 29, "seed": 31, "task_id": 2}
    )
    assert session.task is not None
    task = session.task
    record = json.loads(task.recipe_json)
    recipe = p.recipe_from_dict(record["recipe"])
    assert isinstance(recipe, p.SampledXGBoostGraph)
    sample = recipe.parameter_samples[0][1]
    fit = recipe.fits[0].realization
    assert sample.plan == fit.plan
    assert len(sample.raw) == 2
    assert len(fit.raw) == 3
    assert len(fit.initial_rng) == len(fit.final_rng) == 3
    assert "learner" in json.loads(fit.model_json)
    assert fit.function.version == "frozen-xgboost-vector-v1"
    details = created["view"]["construction_details"]
    assert details == sampled_xgboost_details(record["recipe"])
    assert details is not None
    assert details["fits"][0]["actual_plan"] == record["recipe"]["fits"][0]["realization"]["plan"]
    assert details["fits"][0]["parameter_prior"] == controls["priors"][0]["prior"]
    opened = session.request("open", {"archive": created["archive"], "task_id": 2})
    assert opened["recipe_json"] == created["recipe_json"]
    replayed = session.request("generate", {"record_json": task.recipe_json})
    assert replayed["recipe_json"] == task.recipe_json
    assert session.task is not None
    assert torch.equal(session.task.inputs, task.inputs)
    assert torch.equal(session.task.targets, task.targets)
    session.request(
        "generate",
        {"record_json": task.recipe_json, "frozen_identity": {"seed": 31, "task_id": 3}},
    )
    assert session.task is not None
    next_task = session.task
    assert json.loads(next_task.recipe_json)["recipe"] == record["recipe"]
    assert next_task.episode_id != task.episode_id
    assert not torch.equal(next_task.inputs, task.inputs)


def test_invalid_sampled_xgboost_prior_fails_before_backend_fit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from r0.modules.priors.lib import sampled_xgboost_graph

    def forbidden(*args: object, **kwargs: object) -> None:
        raise AssertionError("backend must not run for invalid prior controls")

    monkeypatch.setattr(sampled_xgboost_graph, "fit_xgboost", forbidden)
    controls = copy.deepcopy(next(iter(sampled_xgboost_examples().values())))
    controls["priors"][0]["prior"]["depth_rate"] = 1.0
    with pytest.raises(ValueError, match="pinned"):
        construct_graph(controls, seed=29, limits=p.CausalLimits())
    controls["priors"][0]["prior"]["depth_rate"] = 0.5
    controls["priors"][0]["node"] = 999
    with pytest.raises(ValueError, match="nodes"):
        construct_graph(controls, seed=29, limits=p.CausalLimits())
    controls["priors"][0]["node"] = 1
    with pytest.raises(ValueError, match="limit"):
        construct_graph(controls, seed=29, limits=p.CausalLimits(parameters=1))
