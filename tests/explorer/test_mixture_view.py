"""Real saved outcomes and online checkpoints keep distinct accounting scopes."""

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from r0.modules import generation as g
from r0.modules import priors as p
from r0.modules.explorer import ExplorerSession
from r0.modules.explorer.lib.mixture_actions import mixture_action
from r0.modules.explorer.lib.mixture_view import inspect_mixture_view


def _request() -> g.RunRequest:
    return g.RunRequest(
        p.LinearRecipe(rows=32, context_rows=16, features=2, signal_features=2, active_features=2),
        seed=3,
        count=1,
        max_seconds=30,
        max_bytes=8 * 1024**2,
    )


def _plan() -> g.CoveragePlan:
    return g.CoveragePlan(
        (g.CoverageStratum("plain", _request()),), total=4, shard_size=1, require_fresh=False
    )


def test_plan_only_does_not_invent_proposed_accepted_queue_or_consumption(tmp_path: Path) -> None:
    plan = replace(_plan(), start=2**53 + 7)
    result = mixture_action(tmp_path, {"plan_json": plan.to_json()})
    view = result["mixture_view"]
    assert view["planned"]["total"] == 4
    assert view["planned"]["strata"][0]["share"]["fraction"] == 1
    assert view["planned"]["strata"][0]["start"] == str(plan.start)
    assert json.loads(result["mixture_view_json"])["planned"]["strata"][0]["start"] == plan.start
    for section in ("saved_campaign", "online_checkpoint", "queued", "cache"):
        assert view[section]["available"] is False
        assert view[section]["count"] is None
    assert list(tmp_path.iterdir()) == []


@pytest.mark.skipif(
    not hasattr(g, "source_quality_request"), reason="source-quality backend unavailable"
)
def test_saved_acceptance_rejection_pending_and_retry_denominators(tmp_path: Path) -> None:
    source = _request()
    factory: Any = getattr(g, "source_quality_request", None)
    policy_type: Any = getattr(p, "SourceQualityPolicy", None)

    def quality(minimum: int) -> g.RunRequest:
        return factory(
            source,
            policy_type(
                "op",
                signal_check=False,
                minimum_active_features=minimum,
                max_attempts=2,
                require_class_match=False,
                version="source-quality-policy-context-v2",
            ),
        )

    plan = g.CoveragePlan(
        (
            g.CoverageStratum("accepted", quality(1)),
            g.CoverageStratum("exhausted", quality(3)),
            g.CoverageStratum("pending", source),
        ),
        total=3,
        shard_size=1,
        require_fresh=False,
    )
    for index in (0, 1):
        result = g.run_coverage_shard(plan, index, tmp_path)
        assert result.returncode == 0, result.stderr
    before = {path: path.read_bytes() for path in tmp_path.rglob("*") if path.is_file()}
    view = inspect_mixture_view(plan.to_json(), campaign_directory=tmp_path)
    saved = view["saved_campaign"]
    assert saved["report"] == g.inspect_coverage(plan, tmp_path)
    assert saved["counts"]["committed"]["count"] == 2
    assert saved["counts"]["committed"]["denominator"] == 3
    assert saved["counts"]["pending"]["count"] == 1
    for field in ("accepted_by_source", "exhausted_by_source"):
        assert saved["counts"][field]["count"] == 1
        assert saved["counts"][field]["denominator"] == 2
    assert saved["counts"]["failed_unresolved"]["count"] == 0
    assert saved["attempts"]["recorded_source_attempts"] == 3
    assert saved["attempts"]["recorded_source_rejected_attempts"] == 2
    assert saved["attempts"]["source_rejection_rate"]["fraction"] == 2 / 3
    assert saved["consumed"]["count"] is None
    assert view["declared_versions"][0]["source_policy"] == "source-quality-policy-context-v2"
    assert {path: path.read_bytes() for path in tmp_path.rglob("*") if path.is_file()} == before
    # Reusing already committed output is not evidence of additional candidates.
    assert g.run_coverage_shard(plan, 0, tmp_path).returncode == 0
    assert inspect_mixture_view(plan.to_json(), campaign_directory=tmp_path) == view
    json.dumps(view, allow_nan=False)


def test_saved_unassessed_is_not_accepted(tmp_path: Path) -> None:
    plan = _plan()
    result = g.run_coverage_shard(plan, 0, tmp_path)
    assert result.returncode == 0, result.stderr
    saved = inspect_mixture_view(plan.to_json(), campaign_directory=tmp_path)["saved_campaign"]
    assert saved["counts"]["committed"]["count"] == 1
    assert saved["counts"]["unassessed"]["count"] == 1
    assert saved["counts"]["accepted_by_source"]["count"] == 0
    assert saved["counts"]["pending"]["count"] == 3


def test_online_checkpoint_excludes_unacknowledged_prefetch_and_preserves_rank_scope() -> None:
    plan = _plan()
    with g.OnlineCoverageStream(plan, rank=1, world_size=2, workers=2) as stream:
        first = next(stream)
        unacknowledged = stream.state_dict()
        before = inspect_mixture_view(plan.to_json(), online_state=unacknowledged)
        assert before["online_checkpoint"]["acknowledged"]["count"] == 0
        assert before["online_checkpoint"]["counts"]["accepted_by_source"]["fraction"] is None
        assert before["queued"]["count"] is None
        assert stream.current is first
        stream.acknowledge(first.task_id, used_for_training=False)
        second = next(stream)
        stream.acknowledge(second.task_id, used_for_training=True)
        state = stream.state_dict()
        original = json.dumps(state, sort_keys=True)
        view = inspect_mixture_view(plan.to_json(), online_state=state)
        checkpoint = view["online_checkpoint"]
        assert checkpoint["checkpoint"] == state
        assert checkpoint["acknowledged"]["count"] == 2
        assert checkpoint["acknowledged"]["denominator"] == 2
        assert checkpoint["scheduled_prefix"]["count"] == 4
        assert checkpoint["counts"]["unassessed"]["count"] == 2
        assert checkpoint["counts"]["checkpoint_recorded_consumed"]["count"] == 1
        assert checkpoint["counts"]["checkpoint_recorded_consumed"]["denominator"] == 2
        assert json.dumps(state, sort_keys=True) == original
        assert stream.state_dict() == state
        with pytest.raises(ValueError, match="different plan"):
            inspect_mixture_view(replace(plan, total=5).to_json(), online_state=state)


def test_campaign_path_and_manifest_are_bound_to_root_and_plan(tmp_path: Path) -> None:
    root = tmp_path / "root"
    campaign = root / "campaign"
    campaign.mkdir(parents=True)
    plan = _plan()
    (campaign / "coverage-plan.json").write_text(plan.to_json())
    data: dict[str, Any] = {"plan_json": plan.to_json(), "campaign_path": "campaign"}
    saved = mixture_action(root, data)["mixture_view"]["saved_campaign"]
    assert saved["counts"]["pending"]["count"] == 4
    for path in ("../outside", str(tmp_path)):
        with pytest.raises(ValueError, match="inside|relative"):
            mixture_action(root, {**data, "campaign_path": path})
    outside = tmp_path / "outside"
    outside.mkdir()
    (root / "link").symlink_to(outside, target_is_directory=True)
    with pytest.raises(ValueError, match="inside"):
        mixture_action(root, {**data, "campaign_path": "link"})
    with pytest.raises(ValueError, match="different plan"):
        mixture_action(root, {**data, "plan_json": replace(plan, total=5).to_json()})
    with pytest.raises(ValueError, match="manifest"):
        mixture_action(root, {**data, "campaign_path": "missing"})


def test_public_session_accounting_needs_no_active_task_and_is_read_only(tmp_path: Path) -> None:
    plan = _plan()
    campaign = tmp_path / "campaign"
    assert g.run_coverage_shard(plan, 0, campaign).returncode == 0
    with g.OnlineCoverageStream(plan, rank=1, world_size=2) as stream:
        item = next(stream)
        stream.acknowledge(item.task_id, used_for_training=False)
        checkpoint = stream.state_dict()
        frozen_checkpoint = json.dumps(checkpoint, sort_keys=True)
        before = {path: path.read_bytes() for path in tmp_path.rglob("*") if path.is_file()}
        session = ExplorerSession(tmp_path)
        assert session.task is None
        data = {
            "plan_json": plan.to_json(),
            "campaign_path": "campaign",
            "online_state": checkpoint,
        }
        result = session.request("mixture_view", data)
        assert result["mixture_view"]["saved_campaign"]["counts"]["committed"]["count"] == 1
        assert result["mixture_view"]["online_checkpoint"]["acknowledged"]["count"] == 1
        assert session.task is None
        assert json.dumps(checkpoint, sort_keys=True) == frozen_checkpoint
        assert stream.state_dict() == checkpoint
        with pytest.raises(ValueError, match="inside"):
            session.request("mixture_view", {**data, "campaign_path": "../outside"})
        assert {path: path.read_bytes() for path in tmp_path.rglob("*") if path.is_file()} == before
