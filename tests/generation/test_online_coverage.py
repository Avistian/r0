"""Finite quotas mix without changing offline source IDs or acknowledging prefetch."""

import json
from collections import Counter
from dataclasses import replace
from pathlib import Path
from threading import Event, Lock

import pytest
import torch

from r0.modules import generation as g
from r0.modules import priors as p
from r0.modules.generation.lib import online_coverage as module
from r0.modules.generation.lib.online_coverage import OnlineCoverageItem, OnlineCoverageStream
from r0.modules.generation.lib.online_coverage_schedule import CoverageTicket
from r0.modules.generation.lib.online_coverage_state import OnlineCoverageState
from r0.modules.generation.lib.requests import generate_requested


def plan(total: int = 7) -> g.CoveragePlan:
    strata: list[g.CoverageStratum] = []
    for key, weight, features in (("a", 4, 2), ("b", 2, 3), ("c", 1, 4)):
        request = g.RunRequest(
            p.LinearRecipe(
                rows=16,
                context_rows=8,
                features=features,
                signal_features=features,
                active_features=features,
            ),
            seed=42,
            count=1,
            max_seconds=30,
            max_bytes=8_000_000,
            sampling=g.RecipeSampling("polynomial"),
        )
        strata.append(g.CoverageStratum(key, request, weight=weight, minimum=0))
    return g.CoveragePlan(tuple(strata), total=total, start=10, shard_size=2)


def same_tensors(left: p.TrainingTask, right: p.TrainingTask) -> None:
    assert left.source_task_id == right.source_task_id
    assert left.episode_id == right.episode_id
    for field in ("inputs", "targets", "scores", "context_indices", "query_indices"):
        assert torch.equal(getattr(left, field), getattr(right, field))


@pytest.mark.parametrize("workers", [1, 3])
def test_exact_fair_order_and_offline_allocation_identity(workers: int):
    campaign = plan()
    allocations = g.coverage_allocations(campaign)
    assert [a.count for a in allocations] == [4, 2, 1]
    offline: dict[int, p.TrainingTask] = {}
    for index in range(sum(a.shards for a in allocations)):
        request = g.coverage_shard(campaign, index).request
        for task_id in range(request.start, request.start + request.count):
            offline[task_id] = generate_requested(request, task_id)
    identities: list[int] = []
    keys: list[str] = []
    with OnlineCoverageStream(campaign, workers=workers) as stream:
        for item in stream:
            assert item.position == len(identities)
            same_tensors(item.task, offline[item.task_id])
            identities.append(item.task_id)
            keys.append(item.stratum)
            stream.acknowledge(item.task_id)
        state = stream.state_dict()
        assert stream.next_position is None
    assert identities == [10, 14, 11, 16, 12, 15, 13]
    assert Counter(keys) == {"a": 4, "b": 2, "c": 1}
    assert state["acknowledged"] == 7
    assert [s["scheduled"] for s in state["strata"]] == [4, 2, 1]


def test_rank_partition_resume_and_zero_ack_prefetch():
    campaign = plan()
    all_items: dict[int, tuple[str, int]] = {}
    for rank in range(3):
        with OnlineCoverageStream(campaign, workers=3, rank=rank, world_size=3) as stream:
            first = next(stream)
            assert first.position == rank
            initial = stream.state_dict()
            assert initial["acknowledged"] == 0
            assert sum(s["scheduled"] for s in initial["strata"]) == 0
            stream.acknowledge(first.task_id)
            all_items[first.position] = (first.stratum, first.task_id)
            pending = next(stream)
            checkpoint = json.loads(json.dumps(stream.state_dict()))
        with OnlineCoverageStream(
            campaign,
            workers=1,
            rank=rank,
            world_size=3,
            state=OnlineCoverageState.from_dict(checkpoint),
        ) as resumed:
            replayed = next(resumed)
            assert replayed.position == pending.position
            same_tensors(replayed.task, pending.task)
            resumed.acknowledge(replayed.task_id)
            all_items[replayed.position] = (replayed.stratum, replayed.task_id)
            for item in resumed:
                assert item.position not in all_items
                all_items[item.position] = (item.stratum, item.task_id)
                resumed.acknowledge(item.task_id)
    assert [all_items[i][1] for i in range(7)] == [10, 14, 11, 16, 12, 15, 13]
    with OnlineCoverageStream(campaign, rank=8, world_size=9) as empty:
        assert list(empty) == []


def test_canonical_prefix_rejects_balanced_but_unreachable_counts():
    campaign = plan()
    with OnlineCoverageStream(campaign) as stream:
        first = next(stream)
        stream.acknowledge(first.task_id)
        data = stream.state_dict()
    # Move the consumed event from a's first .125 event to b's later .25 event.
    for name in ("scheduled", "acknowledged", "trained", "source_acceptance_unassessed"):
        data["strata"][0][name], data["strata"][1][name] = 0, 1
    forged = OnlineCoverageState.from_dict(data)
    with pytest.raises(ValueError, match="canonical scheduled prefix"):
        OnlineCoverageStream(campaign, state=forged)


def test_checkpoint_rejects_changed_plan_partition_fields_and_quota():
    campaign = plan()
    with OnlineCoverageStream(campaign) as stream:
        state = OnlineCoverageState.from_dict(stream.state_dict())
    with pytest.raises(ValueError, match="different plan"):
        OnlineCoverageStream(replace(campaign, total=8), state=state)
    with pytest.raises(ValueError, match="rank partition"):
        OnlineCoverageStream(campaign, world_size=2, state=state)
    with pytest.raises(ValueError, match="known fields"):
        OnlineCoverageState.from_dict({**state.to_dict(), "extra": 1})
    with pytest.raises(ValueError, match="invalid online coverage state"):
        OnlineCoverageState.from_dict({**state.to_dict(), "acknowledged": True})
    data = state.to_dict()
    data["strata"][0].update(scheduled=5, acknowledged=5, source_acceptance_unassessed=5)
    data["acknowledged"] = 5
    with pytest.raises(ValueError, match="stratum quota"):
        OnlineCoverageStream(campaign, state=OnlineCoverageState.from_dict(data))


def test_100m_late_checkpoint_restores_without_scanning_history(monkeypatch: pytest.MonkeyPatch):
    campaign = plan(100_000_000)
    allocations = g.coverage_allocations(campaign)
    with OnlineCoverageStream(campaign) as stream:
        data = stream.state_dict()
    # The largest stratum has the last midpoint; retain every event except that one.
    for saved, allocation in zip(data["strata"], allocations, strict=True):
        count = allocation.count - int(allocation.key == "a")
        saved.update(scheduled=count, acknowledged=count, source_acceptance_unassessed=count)
    data["acknowledged"] = 99_999_999
    state = OnlineCoverageState.from_dict(data)
    task = generate_requested(campaign.strata[0].request, allocations[0].start)
    calls: list[int] = []

    def produce(_: g.RunRequest, ticket: CoverageTicket) -> OnlineCoverageItem:
        calls.append(ticket.task_id)
        return OnlineCoverageItem(ticket.position, ticket.stratum, ticket.task_id, task, None)

    monkeypatch.setattr(module, "_produce_coverage", produce)
    with OnlineCoverageStream(campaign, workers=3, state=state) as stream:
        assert calls == []
        assert len(json.dumps(stream.state_dict())) < 1500
        item = next(stream)
        assert item.position == 99_999_999
        assert item.stratum == "a"
        assert item.task_id == allocations[0].start + allocations[0].count - 1
        stream.acknowledge(item.task_id)
        assert stream.next_position is None
    assert len(calls) == 1


def test_prefetch_bound_and_other_rank_tasks_are_never_generated(monkeypatch: pytest.MonkeyPatch):
    campaign = plan(100_000_000)
    task = generate_requested(campaign.strata[0].request, campaign.start)
    positions: list[int] = []
    three, four = Event(), Event()
    lock = Lock()

    def produce(_: g.RunRequest, ticket: CoverageTicket) -> OnlineCoverageItem:
        with lock:
            positions.append(ticket.position)
            if len(positions) == 3:
                three.set()
            if len(positions) == 4:
                four.set()
        return OnlineCoverageItem(ticket.position, ticket.stratum, ticket.task_id, task, None)

    monkeypatch.setattr(module, "_produce_coverage", produce)
    with OnlineCoverageStream(campaign, workers=3, rank=2, world_size=4) as stream:
        assert positions == []
        item = next(stream)
        assert three.wait(5)
        assert sorted(positions) == [2, 6, 10]
        assert stream.state_dict()["acknowledged"] == 0
        stream.acknowledge(item.task_id)
        assert four.wait(5)
        assert sorted(positions) == [2, 6, 10, 14]
        state = stream.state_dict()
        assert state["acknowledged"] == 1
        assert sum(s["scheduled"] for s in state["strata"]) == 3
        assert sum(s["acknowledged"] for s in state["strata"]) == 1


def test_producer_failure_retains_identity_and_cursor(monkeypatch: pytest.MonkeyPatch):
    error = MemoryError("prefit budget")

    def fail(_: g.RunRequest, ticket: CoverageTicket) -> OnlineCoverageItem:
        assert ticket.task_id == 10
        raise error

    monkeypatch.setattr(module, "_produce_coverage", fail)
    stream = OnlineCoverageStream(plan())
    with stream:
        before = stream.state_dict()
        with pytest.raises(MemoryError) as exc:
            next(stream)
        assert exc.value is error
        assert stream.failure_task_id == 10
        assert stream.next_position == 0
        assert stream.state_dict() == before
        with pytest.raises(MemoryError) as again:
            next(stream)
        assert again.value is error
    assert stream.failure is error
    assert stream.failure_task_id == 10


def test_actual_mlp_tree_coverage_matches_offline_archives(tmp_path: Path):
    configs = Path(__file__).parents[2] / "configs/generation"
    strata = tuple(
        g.CoverageStratum(
            key,
            replace(
                g.load_request(configs / f"tabicl-retried-{family}-cpu.json"), count=1, start=0
            ),
        )
        for key, family in (("a", "mlp"), ("b", "tree"))
    )
    campaign = g.CoveragePlan(strata, total=2, start=4, shard_size=1)
    for index in range(2):
        outcome = g.run_coverage_shard(campaign, index, tmp_path)
        assert outcome.returncode == 0, outcome.stderr
    saved = {
        json.loads(task.recipe_json)["task_id"]: task
        for path in tmp_path.rglob("data-*.zip")
        for task in g.load_group(path)
    }
    with OnlineCoverageStream(campaign, workers=2) as stream:
        for item in stream:
            same_tensors(item.task, saved[item.task_id])
            assert item.accepted_by_source is True
            assert item.training_eligible is False  # legacy source-law diagnostics
            stream.acknowledge(item.task_id, used_for_training=False)
        data = stream.state_dict()
    assert [s["accepted_by_source"] for s in data["strata"]] == [1, 1]


def test_zero_quotas_and_fraction_ties_use_canonical_keys():
    campaign = plan(2)
    assert [a.count for a in g.coverage_allocations(campaign)] == [1, 1, 0]
    reordered = replace(campaign, strata=tuple(reversed(campaign.strata)))
    assert reordered.identity == campaign.identity
    with OnlineCoverageStream(campaign) as stream:
        first = next(stream)
        assert first.stratum == "a"
        stream.acknowledge(first.task_id)
        state = OnlineCoverageState.from_dict(stream.state_dict())
    with OnlineCoverageStream(reordered, state=state) as stream:
        second = next(stream)
        assert second.stratum == "b"
        stream.acknowledge(second.task_id)
        assert list(stream) == []
    data = state.to_dict()
    for name in ("scheduled", "acknowledged", "trained", "source_acceptance_unassessed"):
        data["strata"][0][name], data["strata"][1][name] = 0, 1
    with pytest.raises(ValueError, match="canonical scheduled prefix"):
        OnlineCoverageStream(campaign, state=OnlineCoverageState.from_dict(data))


def test_real_exhausted_stratum_cannot_be_acknowledged_as_training():
    path = Path(__file__).parents[2] / "configs/generation/tabicl-retried-mlp-cpu.json"
    template = g.load_request(path)
    assert template.construction is not None
    controls = json.loads(template.construction.controls_json)
    controls["request"]["max_attempts"] = 1
    controls["request"]["source"]["max_classes"] = 2
    controls["request"]["source"]["shape_options"].update(
        min_seq_len=None, max_seq_len=16, min_train_size=1, max_train_size=2
    )
    run = replace(
        template,
        count=1,
        start=0,
        construction=replace(template.construction, controls_json=json.dumps(controls)),
    )
    campaign = g.CoveragePlan((g.CoverageStratum("rejected", run),), total=1, start=3)
    with OnlineCoverageStream(campaign) as stream:
        item = next(stream)
        assert item.accepted_by_source is False
        assert json.loads(item.task.mechanism_json)["exhausted"] is True
        with pytest.raises(ValueError, match="exhausted source"):
            stream.acknowledge(item.task_id)
        assert stream.current is item
        assert stream.state_dict()["acknowledged"] == 0
        stream.acknowledge(item.task_id, used_for_training=False)
        saved = stream.state_dict()["strata"][0]
        assert saved["acknowledged"] == saved["exhausted_by_source"] == 1
        assert saved["trained"] == saved["accepted_by_source"] == 0


def test_current_ack_close_and_cpu_controls():
    stream = OnlineCoverageStream(plan())
    with pytest.raises(ValueError, match="current coverage"):
        stream.acknowledge(10)
    with stream:
        item = next(stream)
        with pytest.raises(RuntimeError, match="acknowledge"):
            next(stream)
        with pytest.raises(ValueError, match="current coverage"):
            stream.acknowledge(item.task_id + 1)
        with pytest.raises(ValueError, match="current coverage"):
            stream.acknowledge(item.task_id, used_for_training=1)  # type: ignore[arg-type]
    assert stream.current is item
    stream.close()
    with pytest.raises(RuntimeError, match="closed"):
        next(stream)
    with pytest.raises(RuntimeError, match="closed"):
        stream.acknowledge(item.task_id)
    with pytest.raises(ValueError, match="worker count"):
        OnlineCoverageStream(plan(), workers=True)
    campaign = plan()
    cuda = replace(campaign.strata[0], request=replace(campaign.strata[0].request, device="cuda"))
    with pytest.raises(ValueError, match="requires CPU"):
        OnlineCoverageStream(replace(campaign, strata=(cuda, *campaign.strata[1:])))
