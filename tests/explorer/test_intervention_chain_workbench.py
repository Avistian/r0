"""Saved explorer actions retain chain order, parent identity and source replay."""

import json
from pathlib import Path

import pytest
import torch

from r0.modules import generation as g
from r0.modules import priors as p
from r0.modules.explorer import ExplorerSession


def open_source(session: ExplorerSession) -> p.TrainingTask:
    source = p.FunctionalCausalRecipe(
        p.LinearRecipe(rows=16, context_rows=8, features=1, active_features=1, signal_features=1),
        (
            p.FunctionalCausalNode(
                (), p.FrozenLinearFunction(((1.0,),)), p.JointRootBase("gaussian", 1)
            ),
            p.FunctionalCausalNode((0,), p.FrozenLinearFunction(((2.0,),))),
        ),
        ((0, 0),),
        ((1, 0),),
    )
    task = p.generate_task(source, seed=13, task_id=17)
    g.save_group(session.output_dir / "original.zip", [(17, task)], max_bytes=8_000_000)
    session.request("open", {"archive": "original.zip", "task_id": 17})
    return task


def test_chain_append_save_open_replay_and_reset(tmp_path: Path):
    session = ExplorerSession(tmp_path)
    original = open_source(session)
    controls = session.request("chain_controls", {"expected_episode_id": original.episode_id})[
        "chain_controls"
    ]
    first = session.request(
        "chain_append",
        {
            "basis": "origin",
            "policy_json": controls["policy_json"],
            "expected_episode_id": original.episode_id,
            "max_seconds": 30,
        },
    )
    first_id = first["view"]["episode_id"]
    second = session.request(
        "chain_append",
        {
            "basis": "current",
            "policy_json": controls["policy_json"],
            "expected_episode_id": first_id,
            "max_seconds": 30,
        },
    )
    recipe = json.loads(second["recipe_json"])["recipe"]
    assert [s["basis"] for s in recipe["steps"]] == ["origin", "current"]
    assert recipe["steps"][0]["parent_id"] != recipe["steps"][1]["parent_id"]
    reopened = session.request("open", {"archive": second["archive"], "task_id": 17})
    assert reopened["view"]["episode_id"] == second["view"]["episode_id"]
    trace = session.request(
        "graph",
        {
            "expected_episode_id": second["view"]["episode_id"],
            "indices": [9, 2, 9],
            "max_seconds": 30,
            "max_bytes": 8_000_000,
        },
    )["graph"]
    assert trace["kind"] == "intervention_chain"
    assert trace["rows"] == [9, 2, 9]
    assert {node["id"].split(":")[0] for node in trace["nodes"]} == {"origin", "parent", "current"}
    replay = session.request(
        "chain_replay", {"expected_episode_id": second["view"]["episode_id"], "max_seconds": 30}
    )
    assert replay["view"]["episode_id"] == second["view"]["episode_id"]
    reset = session.request(
        "chain_reset", {"expected_episode_id": second["view"]["episode_id"], "max_seconds": 30}
    )
    assert reset["view"]["episode_id"] == original.episode_id
    assert session.task is not None
    assert torch.equal(session.task.inputs, original.inputs)


def test_stale_chain_action_preserves_view_and_artifacts(tmp_path: Path):
    session = ExplorerSession(tmp_path)
    original = open_source(session)
    before = {p.relative_to(tmp_path): p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    for action in ("chain_controls", "chain_append", "chain_replay", "chain_reset"):
        with pytest.raises(ValueError, match="changed"):
            session.request(
                action, {"expected_episode_id": "stale", "basis": "current", "policy_json": "{}"}
            )
    assert (
        session.task is original
        or session.task is not None
        and session.task.episode_id == original.episode_id
    )
    assert {
        p.relative_to(tmp_path): p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()
    } == before


def test_invalid_policy_keeps_active_parent_and_saved_source(tmp_path: Path):
    session = ExplorerSession(tmp_path)
    original = open_source(session)
    archive = (tmp_path / "original.zip").read_bytes()
    with pytest.raises(ValueError, match="explicit typed r0 profile"):
        session.request(
            "chain_append",
            {
                "basis": "current",
                "policy_json": '{"profile":"wrong"}',
                "expected_episode_id": original.episode_id,
                "max_seconds": 30,
            },
        )
    assert session.task is not None
    assert session.task.episode_id == original.episode_id
    assert (tmp_path / "original.zip").read_bytes() == archive
    assert session.request("view", {})["view"]["episode_id"] == original.episode_id


def test_tiny_chain_example_and_unsupported_source_boundary(tmp_path: Path):
    session = ExplorerSession(tmp_path)
    response = session.request("examples", {})
    examples = response["examples"]
    assert response["examples_json"] == {key: json.dumps(value) for key, value in examples.items()}
    recipe = p.recipe_from_dict(examples["Causal chain example (linear fork)"])
    assert isinstance(recipe, p.FunctionalCausalRecipe)
    assert recipe.task.rows == 32
    task = p.generate_task(p.LinearRecipe(rows=16, context_rows=8), seed=13, task_id=17)
    g.save_group(tmp_path / "linear.zip", [(17, task)], max_bytes=8_000_000)
    session.request("open", {"archive": "linear.zip", "task_id": 17})
    with pytest.raises(ValueError, match="ordinary causal"):
        session.request("chain_controls", {"expected_episode_id": task.episode_id})
