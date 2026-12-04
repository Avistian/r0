"""Retained adaptive arithmetic and authenticated artifacts have distinct evidence."""

import json
from dataclasses import replace
from pathlib import Path

import pytest

from r0.modules import generation as g
from r0.modules import priors as p
from r0.modules.explorer import ExplorerSession


def policy(total: int = 10):
    request = g.RunRequest(
        p.LinearRecipe(rows=16, context_rows=8, features=1, signal_features=1, active_features=1),
        seed=5,
        count=1,
        group_size=1,
        max_seconds=30,
        max_bytes=8_000_000,
        sampling=g.RecipeSampling("polynomial"),
    )
    return g.AdaptiveCoveragePolicy(
        g.CoveragePlan(tuple(g.CoverageStratum(key, request) for key in ("a", "b")), total),
        exploration_ppm=200_000,
        smoothing_ppm=500_000,
        max_step_ppm=100_000,
    )


def literal_state():
    initial = g.replay_adaptive_coverage(policy())
    return g.replay_adaptive_coverage(
        policy(),
        (g.SealedCoverageFeedback(initial.plan.identity, "a" * 64, (("a", 0, 5), ("b", 5, 0))),),
    )


def test_literal_adaptive_history_and_displacement_are_read_only(tmp_path: Path):
    session = ExplorerSession(tmp_path)
    state = literal_state()
    document = state.to_json()
    result = session.request("mixture_view", {"adaptive_state_json": document})
    view = result["mixture_adaptive"]
    assert view["evidence"]["status"] == "arithmetic_only"
    assert view["probabilities"] == [["1/2", "1/2"], ["3/5", "2/5"]]
    assert view["updates"][0]["probability_deltas"] == ["1/10", "-1/10"]
    assert [(r["before_count"], r["after_count"]) for r in view["updates"][0]["strata"]] == [
        (5, 6),
        (5, 4),
    ]
    assert view["updates"][0]["reallocated_share"] == pytest.approx(0.1)
    assert view["feedback"][0]["counts"] == [
        {"stratum": "a", "committed": 0, "terminal_failed": 5, "terminal_proposals": 5},
        {"stratum": "b", "committed": 5, "terminal_failed": 0, "terminal_proposals": 5},
    ]
    exact = json.loads(result["mixture_adaptive_json"])
    assert exact["state_json"] == document
    assert exact["state_id"] == state.identity
    assert session.task is None
    assert list(tmp_path.iterdir()) == []


def snapshot(root: Path):
    return {
        str(p.relative_to(root)): (p.read_bytes(), p.stat().st_mtime_ns)
        for p in root.rglob("*")
        if p.is_file()
    }


def test_sealed_sources_verified_without_writes_or_active_task_changes(tmp_path: Path):
    original = g.replay_adaptive_coverage(policy(2))
    out = tmp_path / "round0"
    for index in (0, 1):
        assert g.run_coverage_shard(original.plan, index, out).returncode == 0
    state = g.advance_adaptive_coverage(original, out)
    session = ExplorerSession(tmp_path)
    archive = next(out.rglob("*.zip"))
    task = next(g.load_group(archive))
    session.request(
        "open",
        {
            "archive": str(archive.relative_to(tmp_path)),
            "task_id": str(json.loads(task.recipe_json)["task_id"]),
        },
    )
    active = session.task
    before = snapshot(tmp_path)
    result = session.request(
        "mixture_view",
        {
            "adaptive_state_json": state.to_json(),
            "adaptive_source_paths": ["round0"],
        },
    )
    assert result["mixture_adaptive"]["evidence"]["status"] == "verified_sealed_sources"
    assert session.task is active
    assert snapshot(tmp_path) == before
    forged = g.replay_adaptive_coverage(
        state.policy, (replace(state.feedback[0], counts=(("a", 0, 1), ("b", 1, 0))),)
    )
    with pytest.raises(ValueError, match="sealed source"):
        session.request(
            "mixture_view",
            {"adaptive_state_json": forged.to_json(), "adaptive_source_paths": ["round0"]},
        )
    assert snapshot(tmp_path) == before
    (out / ".coverage.lock").unlink()
    before = snapshot(tmp_path)
    with pytest.raises(ValueError, match="existing seal and lock"):
        session.request(
            "mixture_view",
            {"adaptive_state_json": state.to_json(), "adaptive_source_paths": ["round0"]},
        )
    assert snapshot(tmp_path) == before
    assert not (out / ".coverage.lock").exists()


@pytest.mark.parametrize("paths", [["../escape"], ["/tmp"], [], "round0", [True]])
def test_adaptive_source_paths_refused_without_writes(tmp_path: Path, paths: object):
    with pytest.raises(ValueError, match="inside|relative|every prior"):
        ExplorerSession(tmp_path).request(
            "mixture_view",
            {
                "adaptive_state_json": literal_state().to_json(),
                "adaptive_source_paths": paths,
            },
        )
    assert list(tmp_path.iterdir()) == []


def test_adaptive_admission_and_tampered_probabilities(tmp_path: Path):
    document = json.loads(literal_state().to_json())
    for key, value in (
        ("probabilities", [["1/2", "1/2"], ["1/2", "1/2"]]),
        ("feedback", [document["feedback"][0]] * 17),
    ):
        changed = dict(document)
        changed[key] = value
        with pytest.raises(ValueError, match="replay|16 updates"):
            ExplorerSession(tmp_path).request(
                "mixture_view", {"adaptive_state_json": json.dumps(changed)}
            )
    with pytest.raises(ValueError, match="8 MiB"):
        ExplorerSession(tmp_path).request(
            "mixture_view", {"adaptive_state_json": " " * (8 * 1024**2 + 1)}
        )
    assert list(tmp_path.iterdir()) == []
