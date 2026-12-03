"""Saved Row chain controls keep exact parent/source identity through the guarded worker."""

import json
from pathlib import Path

import pytest

from r0.modules.explorer import ExplorerSession


def test_population_chain_saved_controls_trace_reopen_replay_reset(tmp_path: Path):
    session = ExplorerSession(tmp_path)
    examples = session.request("construction_examples", {})["examples_json"]
    controls_json = next(
        v for k, v in examples.items() if k.startswith("Population DAG: functional linear")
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
    assert record["recipe"]["version"] == "row-population-chain-r0-v1"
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
    assert graph["kind"] == "row_population_intervention_chain"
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


@pytest.mark.parametrize("family", ["native", "vector", "converted"])
def test_typed_population_chain_saved_view(tmp_path: Path, family: str):
    session = ExplorerSession(tmp_path)
    examples = session.request("construction_examples", {})["examples_json"]
    controls_json = next(
        v for k, v in examples.items() if k.startswith(f"Population DAG: {family} linear")
    )
    session.request(
        "construct",
        {
            "controls_json": controls_json,
            "construction_seed": "17",
            "seed": "31",
            "task_id": "37",
            "max_seconds": 30,
        },
    )
    draft = session.request("chain_controls", {})["chain_controls"]["policy_json"]
    result = session.request(
        "chain_append", {"basis": "current", "policy_json": draft, "max_seconds": 30}
    )
    assert result["view"]["recipe"]["recipe"]["version"] == "row-population-chain-r0-v1"
    graph = session.request("graph", {"indices": [9, 2, 9], "max_seconds": 30})["graph"]
    assert graph["kind"] == "row_population_intervention_chain"
    assert graph["chain"]["origin_episode_id"] == graph["chain"]["parent_episode_id"]
