"""Saved GP chain controls keep exact parent/source identity through the guarded worker."""

import json
from pathlib import Path

import pytest

from r0.modules.explorer import ExplorerSession


def test_gp_chain_saved_controls_trace_reopen_replay_reset(tmp_path: Path):
    session = ExplorerSession(tmp_path)
    examples = session.request("construction_examples", {})["examples_json"]
    controls_json = next(
        v
        for k, v in examples.items()
        if k.startswith("GP root DAG: functional linear / regression")
    )
    result = session.request(
        "construct",
        {
            "controls_json": controls_json,
            "construction_seed": "17",
            "seed": "31",
            "task_id": str(2**55 + 7),
            "max_seconds": 30,
        },
    )
    assert session.task is not None
    task = session.task
    assert (
        type(json.loads(task.recipe_json)["recipe"]["base"]["nodes"][0]["function"]["matrix"][0][0])
        is float
    )
    session.request("open", {"archive": result["archive"], "task_id": str(2**55 + 7)})
    draft = session.request("chain_controls", {"expected_episode_id": task.episode_id})[
        "chain_controls"
    ]["policy_json"]
    assert json.loads(draft)["bounds_lifecycle"] == "source-reference-population"
    first = session.request(
        "chain_append",
        {
            "expected_episode_id": task.episode_id,
            "basis": "origin",
            "policy_json": draft,
            "max_seconds": 30,
        },
    )
    second = session.request(
        "chain_append",
        {
            "expected_episode_id": first["view"]["episode_id"],
            "basis": "current",
            "policy_json": draft,
            "max_seconds": 30,
        },
    )
    record = json.loads(second["recipe_json"])
    assert record["task_id"] == 2**55 + 7
    assert record["recipe"]["version"] == "gp-intervention-chain-r0-v1"
    bounds = record["recipe"]["steps"][-1]["policy"]["bounds"][0]
    assert bounds["minimum"] == bounds["maximum"]
    graph = session.request(
        "graph",
        {
            "expected_episode_id": second["view"]["episode_id"],
            "indices": [9, 2, 9],
            "max_seconds": 30,
        },
    )["graph"]
    assert graph["kind"] == "gp_intervention_chain"
    reopened = session.request("open", {"archive": second["archive"], "task_id": str(2**55 + 7)})
    assert reopened["recipe_json"] == second["recipe_json"]
    assert (
        session.request(
            "chain_replay", {"expected_episode_id": second["view"]["episode_id"], "max_seconds": 30}
        )["view"]["episode_id"]
        == second["view"]["episode_id"]
    )
    before = {
        str(f.relative_to(tmp_path)): f.read_bytes() for f in tmp_path.rglob("*") if f.is_file()
    }
    with pytest.raises(ValueError, match="changed"):
        session.request(
            "chain_append",
            {"expected_episode_id": task.episode_id, "basis": "current", "policy_json": draft},
        )
    assert before == {
        str(f.relative_to(tmp_path)): f.read_bytes() for f in tmp_path.rglob("*") if f.is_file()
    }
    assert (
        session.request(
            "chain_reset", {"expected_episode_id": second["view"]["episode_id"], "max_seconds": 30}
        )["view"]["episode_id"]
        == task.episode_id
    )
