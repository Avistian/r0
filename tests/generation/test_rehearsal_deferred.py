"""Exercise offline decisions against paired optimizer checkpoints on a small CPU run."""

import json
import sys
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest


@pytest.fixture
def rehearsal(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setattr(
        sys, "path", ["scripts", "scripts/mixture366", str(Path(__file__).parent), *sys.path]
    )
    helpers = import_module("test_graph_validation_gates")
    runtime = import_module("rehearsal.runtime")
    cpu = import_module("rehearsal.offline_review")
    probe = import_module("graph_supply.fixed_probe")

    def stable(heads: Any) -> Any:
        return helpers.confidence(probe)

    monkeypatch.setattr(probe, "assess", stable)
    monkeypatch.setattr(probe, "EVERY", 2)
    monkeypatch.setattr(cpu.review_rules, "EVERY", 3)
    return SimpleNamespace(
        h=helpers,
        offline=cpu,
        live=runtime,
        stability=runtime.stability,
        paired_session=runtime.paired_session,
        launch=import_module("rehearsal.launch"),
        history=import_module("rehearsal.history"),
    )


def train(m: Any, root: Path, n: int) -> Any:
    windows, plans = m.h.pair(m)
    run = m.paired_session.Session(root, windows, plans, defer_reviews=True)
    for i in range(n):
        m.h.advance(run, i)
    return run


def result(m: Any, sha: str, scope: str, value: float) -> dict[str, Any]:
    return dict(sha256=sha, scores=m.h.review(m.offline.review_rules, scope, value))


@pytest.mark.parametrize("final", [False, True])
def test_review_failure_blocks_later_resumption_or_handoff(
    rehearsal: Any, tmp_path: Path, final: bool
) -> None:
    m = rehearsal
    root = tmp_path / "A"
    train(m, root, 6 if final else 3)
    entry = m.live.checkpoint_store.latest(root)[1]
    losses = iter([0.45, 0.46, 0.47] if not final else [0.4] * 5)
    full = iter([0.48, 0.481])

    def scores(path: Path, sha: str, scope: str) -> Any:
        return result(m, sha, scope, next(losses if scope == "fast" else full))

    with pytest.raises(m.stability.Stop, match="rejected"):
        m.offline.run(root, scores)
    assert m.live.checkpoint_store.latest(root)[1] == entry
    failure = m.offline.deferred.receipt_path(root, entry["sha256"])
    assert json.loads(failure.read_bytes())["status"] == "REJECT"
    with pytest.raises(m.stability.Stop, match="reject"):
        m.launch.parents(tmp_path, "B" if final else "A", 0 if final else 12)
    if not final:
        windows, plans = m.h.pair(m)
        with pytest.raises(m.stability.Stop, match="reject"):
            m.paired_session.Session(root, windows, plans, defer_reviews=True, resume_run=True)


def test_checkpoint_only_retries_do_not_need_a_training_worker(
    rehearsal: Any, tmp_path: Path
) -> None:
    m = rehearsal
    train(m, tmp_path, 2)
    calls: list[str] = []

    def score(path: Path, sha: str, scope: str) -> Any:
        calls.append(scope)
        if len(calls) == 2:
            raise TimeoutError("local only")
        return result(m, sha, scope, 0.4)

    with pytest.raises(TimeoutError, match="local"):
        m.offline.run(tmp_path, score)
    assert m.offline.run(tmp_path, score)["status"] == "PARTIAL"
    assert calls == ["fast", "A", "A", "fast"]
    assert m.offline.run(tmp_path, m.h.incomplete)["status"] == "PARTIAL"


def test_rejection_of_tamper_and_changed_checkpoint_during_review(
    rehearsal: Any, tmp_path: Path
) -> None:
    m = rehearsal
    run = train(m, tmp_path, 1)

    def advance(path: Path, sha: str, scope: str) -> Any:
        if scope == "fast":
            m.h.advance(run, 1)
        return result(m, sha, scope, 0.4)

    with pytest.raises(ValueError, match="changed during"):
        m.offline.run(tmp_path, advance)
    path = m.live.on_track._path(tmp_path / "reviews", 3)
    path.write_bytes(b"bad")
    with pytest.raises(ValueError, match="changed review"):
        m.offline.run(tmp_path, m.h.incomplete)


def test_offline_curve_uses_the_real_learner_clock_and_zero_paid_review_seconds(
    rehearsal: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    m = rehearsal
    root = tmp_path / "A"
    run = train(m, root, 6)
    with pytest.raises(m.stability.Stop, match="review"):
        m.launch.parents(tmp_path, "B", 0)
    state = m.live.checkpoint_store._load(root, previous=False)

    def stable(path: Path, sha: str, scope: str) -> Any:
        return result(m, sha, scope, 0.4)

    receipt = m.offline.run(root, stable)
    marker = m.history.validation(root, state)
    assert marker["final"]["step"] == 12
    expected = [
        (0, "fast", 0),
        (0, "A", 0),
        (3, "fast", 6),
        (6, "fast", 12),
        (9, "fast", 18),
        (12, "fast", 24),
        (12, "A", 24),
    ]
    rows = m.history.offline_rows(root, state, 100)
    assert [(r["stage_updates"], r["scope"], r["tables"] - 100) for r in rows] == expected
    assert all(r["seconds"] == 1.5 and r["worker_seconds"] == 0 for r in rows)
    # The small fixture lacks a campaign inventory. Isolate that separate check here.
    calls: list[Any] = []

    def accept(
        storage: Path, stage: str, cursor: int, parents: list[str], *, approvals: dict[str, Any]
    ) -> None:
        calls.append((stage, cursor, parents, approvals))

    monkeypatch.setattr(m.live, "predecessors", accept)
    assert m.launch.parents(tmp_path, "B", 0) == ([receipt["checkpoint"]], {"A": receipt})
    assert calls == [("B", 0, [receipt["checkpoint"]], {"A": receipt})]
    assert not run.stopped


def test_rehearsal_has_no_evaluator_or_review_mailbox(rehearsal: Any) -> None:
    import inspect

    m = rehearsal
    assert "dev_worker" not in vars(m.launch)
    assert "reviewer" not in vars(m.live)
    assert "offline_review" not in repr(m.launch.PAYLOAD)
    assert list(inspect.signature(m.launch.wait).parameters) == [
        "call",
        "connection_error",
        "deadline",
    ]
    assert m.launch.remote().__code__.co_consts.count("review") == 0
    assert m.live.predecessors(Path("unused"), "A", 0, [], approvals={})[1] is None
    with pytest.raises(ValueError, match="approval"):
        m.live.predecessors(Path("unused"), "B", 0, ["bad"], approvals={})
    with pytest.raises(ValueError, match="approval"):
        m.live.predecessors(Path("unused"), "A", 0, [], approvals={"A": {}})


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf")])
def test_bad_optimizer_output_stops_before_another_batch(
    rehearsal: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, bad: float
) -> None:
    import torch

    m = rehearsal
    run = train(m, tmp_path, 0)
    head = run.windows[True].trainer
    step = head.optimizer.step

    def corrupt() -> None:
        step()
        with torch.no_grad():
            next(head.net.parameters()).flatten()[0] = bad

    monkeypatch.setattr(head.optimizer, "step", corrupt)
    with pytest.raises(m.stability.Stop, match="nonfinite weights"):
        m.h.advance(run, 0)
    assert run.stopped
    assert run.windows[False].step == 0
    assert m.live.checkpoint_store.latest(tmp_path)[1]["step"] == 0
    events = [json.loads(line) for line in (tmp_path / "events.jsonl").read_text().splitlines()]
    assert events[-1]["section"] == "halt"
    assert not list((tmp_path / "offline").glob("*.json"))


@pytest.mark.parametrize("part", ["retained", "score", "snapshot"])
def test_a_cached_pass_cannot_hide_a_lost_snapshot_or_changed_score(
    rehearsal: Any, tmp_path: Path, part: str
) -> None:
    m = rehearsal
    train(m, tmp_path, 6)

    def score(path: Path, sha: str, scope: str) -> Any:
        return result(m, sha, scope, 0.4)

    proof = m.offline.run(tmp_path, score)
    digest = proof["checkpoint"]
    directory = tmp_path / "offline"
    keep = directory / (digest + ".retained.json")
    index = json.loads(keep.read_bytes())
    assert index["best_step"] == 0
    assert [r["step"] for r in index["snapshots"]] == [0, 6, 9, 12]
    assert m.offline.run(tmp_path, m.h.incomplete)["status"] == "PASS"
    if part == "snapshot":
        path = m.live.on_track._path(tmp_path / "reviews", index["best_step"])
        path.write_bytes(b"bad")
    elif part == "retained":
        keep.write_text(json.dumps(dict(index, best_step=12)))
    else:
        sha = proof["results"][0]["sha256"]
        path = directory / (sha + "-fast.json")
        path.write_text(json.dumps(result(m, sha, "fast", 0.5)))
    with pytest.raises(ValueError, match="retained|scope"):
        m.offline.run(tmp_path, m.h.incomplete)
