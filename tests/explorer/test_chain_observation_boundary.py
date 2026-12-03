"""Nested policies refuse retained outer observation receipts without side effects."""

import json
from pathlib import Path

import pytest

from r0.modules import generation as g
from r0.modules import priors as p
from r0.modules.explorer import ExplorerSession


@pytest.mark.parametrize("ordered", [False, True])
@pytest.mark.parametrize("action", ["chain_controls", "chain_append"])
def test_observed_chain_source_is_refused_before_any_saved_attempt(
    tmp_path: Path, ordered: bool, action: str
):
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
    mask = p.MissingnessPlan("mcar", (0,), probability=1.0)
    observation = (
        g.OrderedObservationRequest.from_sequence(
            p.ObservationSequence((p.MaskObservationStage(mask),)), seed=19
        )
        if ordered
        else g.ObservationRequest(mask)
    )
    run = g.run_generation(
        g.RunRequest(
            source,
            seed=13,
            start=17,
            count=1,
            group_size=1,
            max_seconds=30,
            max_bytes=8_000_000,
            observation=observation,
        ),
        tmp_path / "observed",
    )
    assert run.completed == 1, run
    archive = next((tmp_path / "observed").rglob("data-*.zip"))
    session = ExplorerSession(tmp_path)
    session.request("open", {"archive": str(archive.relative_to(tmp_path)), "task_id": "17"})
    active = session.task
    assert active is not None
    assert active.observation_truth is not None
    assert active.missing_mask is not None
    assert active.missing_mask.all()
    record = json.loads(active.recipe_json)
    assert record["recipe"]["version"] == source.version
    assert set(record) != {"recipe", "seed", "task_id", "execution"}
    policy = {
        "profile": "explicit-typed-policy-r0-v1",
        "streams": ["3", "5", "7"],
        "kind": "hard",
        "mode": "matched",
        "count": 1,
        "eligibility": [0],
        "locations": [{"node": 0, "channels": [0]}],
    }
    before = {
        str(path.relative_to(tmp_path)): (path.read_bytes(), path.stat().st_mtime_ns)
        if path.is_file()
        else None
        for path in tmp_path.rglob("*")
    }
    with pytest.raises(ValueError, match="observed|wrapped|observation"):
        session.request(
            action,
            {
                "basis": "current",
                "policy_json": json.dumps(policy),
                "expected_episode_id": active.episode_id,
                "max_seconds": 30,
            },
        )
    assert session.task is active
    assert {
        str(path.relative_to(tmp_path)): (path.read_bytes(), path.stat().st_mtime_ns)
        if path.is_file()
        else None
        for path in tmp_path.rglob("*")
    } == before
