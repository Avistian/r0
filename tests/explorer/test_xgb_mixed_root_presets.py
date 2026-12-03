"""Actual-parent XGBoost fits descendants while preserving mixed authored roots."""

import json
from pathlib import Path

import pytest
import torch

from r0.modules import priors as p
from r0.modules.explorer import ExplorerSession


@pytest.mark.parametrize(
    "population", ["support-only", "batch-refit-reference", "independent-ancestors"]
)
def test_mixed_root_xgboost_fits_descendant_and_replays(tmp_path: Path, population: str):
    session = ExplorerSession(tmp_path)
    examples = session.request("construction_examples", {})["examples"]
    variants = {
        name: value
        for name, value in examples.items()
        if name.startswith(f"Population XGBoost: {population}") and "mixed vector root" in name
    }
    assert len(variants) == 1
    name, controls = next(iter(variants.items()))
    assert "fitted numeric descendant" in name
    assert [plan["node"] for plan in controls["plans"]] == [1]
    seed, task_id = (23, 29) if population == "independent-ancestors" else (71, 73)
    source = p.generate_task(p.recipe_from_dict(controls["base"]), seed=seed, task_id=task_id)
    result = session.request(
        "construct", dict(controls=controls, construction_seed=17, seed=seed, task_id=task_id)
    )
    assert session.task is not None
    assert torch.equal(session.task.inputs, source.inputs)
    record = json.loads(result["recipe_json"])["recipe"]
    assert record["base"]["nodes"][0] == json.loads(json.dumps(controls["base"]["nodes"][0]))
    assert (record["fit_seed"], record["fit_task_id"]) == (71, 73)
    assert [fit["node"] for fit in record["fits"]] == [1]
    assert session.request("xgboost_population_replay", {})["recipe_json"] == result["recipe_json"]
    opened = session.request("open", {"archive": result["archive"], "task_id": task_id})
    assert opened["recipe_json"] == result["recipe_json"]
