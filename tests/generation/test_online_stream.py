"""Online and saved generation share identities; consumption owns resume progress."""

import json
from dataclasses import asdict, replace
from pathlib import Path
from threading import Event, Lock
from typing import Any

import pytest
import torch

from r0.modules import generation as g
from r0.modules import priors as p
from r0.modules.generation.lib import online_stream as module
from r0.modules.generation.lib.online_state import OnlineStreamState
from r0.modules.generation.lib.online_stream import OnlineDatasetItem, OnlineDatasetStream
from r0.modules.generation.lib.requests import generate_requested
from r0.modules.generation.lib.tabicl_source_construction import source_planning_task


def request(count: int = 6, start: int = 17) -> g.RunRequest:
    return g.RunRequest(
        p.LinearRecipe(rows=16, context_rows=8, features=2, signal_features=2, active_features=2),
        seed=42,
        count=count,
        start=start,
        max_seconds=30,
        max_bytes=8_000_000,
        sampling=g.RecipeSampling("polynomial"),
    )


def assert_same(a: p.TrainingTask, b: p.TrainingTask) -> None:
    assert a.recipe_json == b.recipe_json
    assert a.mechanism_json == b.mechanism_json
    assert a.source_task_id == b.source_task_id
    for field in ("inputs", "targets", "scores", "context_indices", "query_indices"):
        assert torch.equal(getattr(a, field), getattr(b, field))


@pytest.mark.parametrize("workers", [1, 3])
def test_same_outputs_as_saved_run_factory(workers: int):
    run = request()
    seen: list[int] = []
    with OnlineDatasetStream(run, workers=workers) as stream:
        for item in stream:
            assert item.accepted_by_source is None
            assert_same(item.task, generate_requested(run, item.task_id))
            seen.append(item.task_id)
            stream.acknowledge(item.task_id)
        assert stream.next_task_id is None
        state = stream.state_dict()
    assert seen == list(range(17, 23))
    assert state["acknowledged"] == state["trained"] == 6
    assert state["accepted_by_source"] == 0
    assert state["source_acceptance_unassessed"] == 6


def test_unacknowledged_prefetch_replays_after_resume_with_different_workers(tmp_path: Path):
    run = request()
    with OnlineDatasetStream(run, workers=3) as stream:
        first = next(stream)
        stream.acknowledge(first.task_id)
        second = next(stream)
        state = stream.state_dict()
        assert state["acknowledged"] == 1
        with pytest.raises(RuntimeError, match="acknowledge"):
            next(stream)
        checkpoint = tmp_path / "stream.json"
        checkpoint.write_text(json.dumps(state))
    restored = OnlineStreamState.from_dict(json.loads(checkpoint.read_text()))
    with OnlineDatasetStream(run, workers=1, state=restored) as resumed:
        replayed = next(resumed)
        assert replayed.task_id == second.task_id
        assert_same(replayed.task, second.task)
        resumed.acknowledge(replayed.task_id, used_for_training=False)
        assert resumed.state_dict()["acknowledged"] == 2
        assert resumed.state_dict()["trained"] == 1


def test_rank_partitions_are_disjoint_exhaustive_and_resume_bound():
    run = request(count=7)
    identities: list[int] = []
    for rank in range(3):
        with OnlineDatasetStream(run, workers=2, rank=rank, world_size=3) as stream:
            for item in stream:
                assert_same(item.task, generate_requested(run, item.task_id))
                identities.append(item.task_id)
                stream.acknowledge(item.task_id)
            saved = OnlineStreamState.from_dict(stream.state_dict())
        with pytest.raises(ValueError, match="rank partition"):
            OnlineDatasetStream(run, rank=rank, world_size=4, state=saved)
    assert sorted(identities) == list(range(17, 24))
    assert len(set(identities)) == 7
    with OnlineDatasetStream(run, rank=8, world_size=9) as empty:
        assert list(empty) == []


def test_100m_stream_is_lazy_and_prefetch_is_bounded(monkeypatch: pytest.MonkeyPatch):
    base = request(count=1)
    task = generate_requested(base, base.start)
    run = request(count=100_000_000)
    calls: list[int] = []
    lock = Lock()
    three = Event()
    four = Event()

    def produce(_: g.RunRequest, task_id: int) -> OnlineDatasetItem:
        with lock:
            calls.append(task_id)
            if len(calls) == 3:
                three.set()
            if len(calls) == 4:
                four.set()
        return OnlineDatasetItem(task_id, task, None)

    monkeypatch.setattr(module, "_produce", produce)
    with OnlineDatasetStream(run, workers=3) as stream:
        assert calls == []
        assert len(json.dumps(stream.state_dict())) < 512
        item = next(stream)
        assert three.wait(5)
        assert len(calls) == 3
        assert stream.state_dict()["acknowledged"] == 0
        stream.acknowledge(item.task_id)
        assert four.wait(5)
        assert len(calls) == 4
        assert stream.state_dict()["acknowledged"] == 1
    assert len(calls) == 4


def test_failure_does_not_advance_and_retains_original_exception(monkeypatch: pytest.MonkeyPatch):
    error = MemoryError("resource admission failed")

    def fail(_: g.RunRequest, task_id: int) -> OnlineDatasetItem:
        assert task_id == 17
        raise error

    monkeypatch.setattr(module, "_produce", fail)
    with OnlineDatasetStream(request(), workers=1) as stream:
        before = stream.state_dict()
        with pytest.raises(MemoryError) as exc:
            next(stream)
        assert exc.value is error
        assert stream.failure is error
        assert stream.current is None
        assert stream.next_task_id == 17
        assert stream.state_dict() == before
        with pytest.raises(MemoryError) as repeated:
            next(stream)
        assert repeated.value is error


def test_state_restore_does_not_generate(monkeypatch: pytest.MonkeyPatch):
    run = request()
    with OnlineDatasetStream(run) as stream:
        state = OnlineStreamState.from_dict(stream.state_dict())

    def fail(*args: Any, **kwargs: Any):
        raise AssertionError("restoring stream state must not generate or fit")

    monkeypatch.setattr(module, "generate_requested", fail)
    with OnlineDatasetStream(run, state=state) as restored:
        assert restored.state_dict() == state.to_dict()
    with pytest.raises(ValueError, match="request or rank"):
        OnlineDatasetStream(replace(run, seed=43), state=state)


@pytest.mark.parametrize("field", ["rank", "world_size", "acknowledged", "trained"])
def test_state_rejects_boolean_integer_aliases(field: str):
    with OnlineDatasetStream(request()) as stream:
        data = stream.state_dict()
    data[field] = True
    with pytest.raises(ValueError, match="invalid online stream state"):
        OnlineStreamState.from_dict(data)


def test_state_rejects_fields_counters_and_consumption_past_end():
    run = request(count=1)
    with OnlineDatasetStream(run) as stream:
        data = stream.state_dict()
    with pytest.raises(ValueError, match="known fields"):
        OnlineStreamState.from_dict({**data, "unknown": 1})
    with pytest.raises(ValueError, match="invalid online stream state"):
        OnlineStreamState.from_dict({**data, "acknowledged": 1})
    too_far = OnlineStreamState.from_dict(
        {
            **data,
            "acknowledged": 2,
            "source_acceptance_unassessed": 2,
        }
    )
    with pytest.raises(ValueError, match="beyond"):
        OnlineDatasetStream(run, state=too_far)


def exhausted_request() -> g.RunRequest:
    task = source_planning_task()
    source = p.TabICLSourceRequest(
        p.TabICLAddressing(0, 7, 3, 2),
        p.TabICLShapeOptions(
            min_features=2,
            max_features=4,
            min_seq_len=None,
            max_seq_len=16,
            min_train_size=1,
            max_train_size=2,
        ),
        max_classes=2,
    )
    controls = {
        "topology": "tabicl-retried-source",
        "version": "tabicl-retry-construction-r0-v1",
        "task": asdict(task),
        "request": asdict(p.TabICLRetryRequest(source, max_attempts=1)),
    }
    return g.RunRequest(
        task,
        seed=33,
        count=1,
        start=3,
        max_seconds=180,
        max_bytes=32_000_000,
        construction=g.GraphConstruction(json.dumps(controls), 0),
    )


def test_real_exhausted_candidate_remains_inspectable_and_cannot_count_as_trained():
    with OnlineDatasetStream(exhausted_request()) as stream:
        item = next(stream)
        assert item.accepted_by_source is False
        assert json.loads(item.task.mechanism_json)["exhausted"] is True
        with pytest.raises(ValueError, match="exhausted source"):
            stream.acknowledge(item.task_id)
        assert stream.current is item
        assert stream.state_dict()["acknowledged"] == 0
        stream.acknowledge(item.task_id, used_for_training=False)
        assert stream.state_dict()["trained"] == 0
        assert stream.state_dict()["exhausted_by_source"] == 1
        with pytest.raises(StopIteration):
            next(stream)


def test_real_mixed_sources_match_saved_archives_with_parallel_prefetch(tmp_path: Path):
    config = Path(__file__).parents[2] / "configs/generation/tabicl-retried-mix-cpu.json"
    run = replace(g.load_request(config), count=2)
    archive = tmp_path / "offline.zip"
    originals = [generate_requested(run, task_id) for task_id in (4, 5)]
    g.save_group(archive, zip((4, 5), originals, strict=True), max_bytes=32_000_000)
    saved = list(g.load_group(archive))
    with OnlineDatasetStream(run, workers=2) as stream:
        for expected, original in zip(saved, originals, strict=True):
            item = next(stream)
            assert_same(item.task, original)
            assert torch.equal(item.task.inputs, expected.inputs)
            assert torch.equal(item.task.targets, expected.targets)
            assert item.accepted_by_source is True
            assert item.training_eligible is False  # legacy source-law diagnostics
            stream.acknowledge(item.task_id, used_for_training=False)
        assert stream.state_dict()["accepted_by_source"] == 2


def test_acknowledgement_and_closed_stream_guard():
    stream = OnlineDatasetStream(request())
    with pytest.raises(ValueError, match="current online"):
        stream.acknowledge(17)
    with stream:
        item = next(stream)
        with pytest.raises(ValueError, match="current online"):
            stream.acknowledge(item.task_id + 1)
        with pytest.raises(ValueError, match="current online"):
            stream.acknowledge(True)
    assert stream.current is item
    stream.close()
    with pytest.raises(RuntimeError, match="closed"):
        next(stream)
    with pytest.raises(RuntimeError, match="closed"):
        stream.acknowledge(item.task_id)


def test_admitted_controls_cannot_change_during_iteration():
    with OnlineDatasetStream(request()) as stream:
        for name, value in (("workers", 100_000_000), ("request", request(count=100_000_000))):
            with pytest.raises(AttributeError, match="has no setter"):
                setattr(stream, name, value)
    with pytest.raises(ValueError, match="worker count"):
        OnlineDatasetStream(request(), workers=True)
    with pytest.raises(ValueError, match="requires CPU"):
        OnlineDatasetStream(replace(request(), device="cuda"))
