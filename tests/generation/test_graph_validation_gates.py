"""Paired step clocks, stopping, immutable snapshots, recovery and promotion."""

import json
import sys
from copy import deepcopy
from importlib import import_module
from pathlib import Path
from statistics import fmean
from types import SimpleNamespace
from typing import Any

import pytest
import torch


@pytest.fixture
def modules(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setattr(sys, "path", ["scripts", "scripts/mixture366", *sys.path])
    names = (
        "paired_session",
        "on_track",
        "stage_checkpoint",
        "stability",
        "fixed_probe",
        "review_rules",
        "dev_worker",
    )
    return SimpleNamespace(**{n: import_module("graph_supply." + n) for n in names})


def review(rules: Any, scope: str, loss: float) -> dict[str, Any]:
    a = dict(log_loss=0.5, normalized_accuracy=0.6, relative_loss=loss)
    b = dict(rmse=1.0, r2=-0.2, relative_loss=loss)
    return dict(
        scope=scope,
        version=rules.VERSION,
        panel=rules.PANELS[scope],
        queries=128,
        datasets=9 if scope == "fast" else 48,
        splits=2,
        context_cap=rules.CAPS[scope],
        min_context=620,
        full_length={
            task: k for task, k in zip(rules.TASKS, rules.AT_CAP[scope], strict=True) if k
        },
        full_length_relative_loss=loss,
        **({} if scope == "fast" else {"short_length_relative_loss": loss}),
        seconds=1.5,
        by_task=dict(binary=a, multiclass=a, regression=b),
        loss=fmean((loss, loss, loss)),
    )


def confidence(probe: Any, score: float = 0.5) -> dict[str, Any]:
    return dict(
        panel=probe.SEAL,
        seconds=1.75,
        buckets=[
            dict(rows=n, task=task, count=k, loss=0.3, skill=score, spread=0.5)
            for n, counts in probe.COUNTS.items()
            for task, k in zip(probe.TASKS, counts, strict=True)
        ],
    )


def test_separate_monitoring_clocks_and_reset_on_tie(modules: Any) -> None:
    rules = modules.review_rules
    assert modules.fixed_probe.EVERY == 1000
    assert rules.EVERY == 5000
    rows = [
        dict(step=i * 5000, fast=review(rules, "fast", v))
        for i, v in enumerate([1.0, 0.5, 0.6, 0.6, 0.7, 0.8])
    ]
    assert rules.trajectory(rows[:-1])["increases"] == 1
    assert rules.trajectory(rows) == dict(best_step=5000, best_loss=0.5, increases=2, stop=True)
    with pytest.raises(ValueError, match="after"):
        rules.trajectory([*rows, dict(step=30000, fast=review(rules, "fast", 0.1))])
    with pytest.raises(ValueError, match="out-of-order"):
        rules.trajectory(rows[1:])
    for stage in "ABC":
        start = review(rules, stage, 0.49)
        assert rules.boundary(start, start, stage)["stop"] is False
        assert rules.boundary(start, review(rules, stage, 0.50), stage)["stop"] is True
        with pytest.raises(ValueError, match="panel"):
            rules.boundary(start, review(rules, "fast", 0.45), stage)
        for field, value in (
            ("loss", float("nan")),
            ("panel", "other"),
            ("queries", 60),
            ("truth", [3]),
        ):
            with pytest.raises(ValueError, match="development|panel"):
                rules.validate({**start, field: value}, stage)


def test_stage_reports_are_checked_for_each_context_length(modules: Any) -> None:
    rules = modules.review_rules
    for scope in ("A", "B", "C"):
        data = review(rules, scope, 0.5)
        assert rules.validate(data, scope) == 0.5
        for wrong in (0.25, -0.01, float("nan"), None):
            with pytest.raises(ValueError, match="length"):
                rules.validate(dict(data, short_length_relative_loss=wrong), scope)
        data.pop("short_length_relative_loss")
        with pytest.raises(ValueError, match="fields"):
            rules.validate(data, scope)


def pair(m: Any, stage: str = "A") -> Any:
    windows = {}
    plans = {}
    for k in (True, False):
        engine = m.stability.make(stage, k, steps=6, profile="cpu", device=torch.device("cpu"))
        windows[k] = m.stability.learner.Window(engine, initial=0, target=2)
        plans[k] = dict(stage=stage, steps=6, version="fixed", seed=35, offset=0)
    return windows, plans


def advance(run: Any, i: int) -> None:
    episode = import_module("graph_supply_audit.recovery").episode
    cls = episode(2 * i)[0]
    run.add(cls, last=True)
    reg = episode(2 * i + 1)[0]
    y = reg.values[..., 0] + reg.values[..., 1]
    run.add(type(reg)(reg.values, y[:, :14], y[:, 14:]), last=True)
    run.boundary(4 * (i + 1))


@pytest.fixture
def short(modules: Any, monkeypatch: pytest.MonkeyPatch) -> Any:
    p = modules.fixed_probe

    def fixed(heads: Any) -> Any:
        return confidence(p)

    monkeypatch.setattr(p, "EVERY", 2)
    monkeypatch.setattr(modules.review_rules, "EVERY", 3)
    monkeypatch.setattr(p, "assess", fixed)
    return modules


def incomplete(*args: Any) -> dict[str, Any]:
    return {}


def test_keep_best_plus_three_and_bind_full_review_to_transferred_weights(
    short: Any, tmp_path: Path
) -> None:
    m = short
    ck = m.stage_checkpoint
    calls: list[str] = []
    fast = iter([0.30, 0.40, 0.35, 0.46, 0.39])
    full = iter([0.53, 0.39])

    def check(p: Path, sha: str, scope: str) -> Any:
        restored = m.dev_worker.restore(p, sha)
        assert all(not head.training for head in restored.values())
        calls.append(scope)
        return dict(
            sha256=sha,
            scores=review(m.review_rules, scope, next(fast if scope == "fast" else full)),
        )

    windows, plans = pair(m)
    run = m.paired_session.Session(tmp_path, windows, plans, reviewer=check)
    for i in range(3):
        advance(run, i)
    restored, plans = pair(m)
    run = m.paired_session.Session(tmp_path, restored, plans, reviewer=check, resume_run=True)
    for i in range(3, 6):
        advance(run, i)
    assert calls == ["fast", "A", "fast", "fast", "fast", "fast", "A"]
    assert run.monitor.marker["final"]["step"] == 12
    assert [r["step"] for r in run.monitor.marker["synthetic"]] == list(range(0, 13, 2))
    snapshots = {int(p.stem.split("-")[-1]) for p in (tmp_path / "reviews").glob("review-*.pt")}
    assert snapshots == {0, 6, 9, 12}
    assert len(list(tmp_path.glob("stage-*.pt"))) == 3
    assert ck.latest(tmp_path, older=True)[1]["step"] == 8
    assert ck.latest(tmp_path, previous=True)[1]["step"] == 10
    entry = ck.latest(tmp_path)[1]
    assert entry["step"] == 12
    next_pair, next_plans = pair(m, "B")
    anchor = dict(classification=0.61, regression=0.52)
    evidence = m.stability.Evidence(
        0.01, 0.35, 68.0, 0.01, True, 1.0, 2.0, True, anchor, anchor, 0.05
    )
    ck.advance_pair(tmp_path, next_pair, source_digest=entry["sha256"], evidence=evidence)
    assert next_pair[False].trainer.review_required
    with pytest.raises(ValueError, match="reviewer"):
        m.paired_session.Session(tmp_path / "B", next_pair, next_plans, incomplete, panel="bypass")
    changed = deepcopy(run.monitor.marker)
    changed["final"]["weights"] = "altered"
    states = {name: restored[k].trainer.net.state_dict() for k, name in m.on_track.HEADS.items()}
    with pytest.raises(m.stability.Stop, match="these weights"):
        m.on_track.verify(changed, "A", 12, final_states=states)


def test_two_worsening_checks_stop_after_recovery(short: Any, tmp_path: Path) -> None:
    m = short
    losses = iter([0.3, 0.4, 0.5])

    def evaluate(p: Path, sha: str, scope: str) -> Any:
        return dict(
            sha256=sha,
            scores=review(m.review_rules, scope, next(losses) if scope == "fast" else 0.4),
        )

    run = m.paired_session.Session(tmp_path, *pair(m), reviewer=evaluate)
    advance(run, 0)
    advance(run, 1)
    restored = m.paired_session.Session(tmp_path, *pair(m), reviewer=evaluate, resume_run=True)
    with pytest.raises(m.stability.Stop, match="increased twice"):
        advance(restored, 2)
    assert restored.stopped
    assert m.stage_checkpoint.latest(tmp_path)[1]["step"] == 4
    with pytest.raises(m.stability.Stop, match="stopped"):
        m.paired_session.Session(tmp_path, *pair(m), reviewer=evaluate, resume_run=True)
    assert json.loads((tmp_path / "reviews/index.json").read_text())["decision"]["increases"] == 2


def test_worse_full_review_blocks_the_stage_despite_healthy_fast_score(
    short: Any, tmp_path: Path
) -> None:
    m = short
    losses = iter([0.4, 0.51])

    def evaluate(p: Path, sha: str, scope: str) -> Any:
        return dict(
            sha256=sha,
            scores=review(m.review_rules, scope, 0.25 if scope == "fast" else next(losses)),
        )

    run = m.paired_session.Session(tmp_path, *pair(m), reviewer=evaluate)
    for i in range(5):
        advance(run, i)
    with pytest.raises(m.stability.Stop, match="full development"):
        advance(run, 5)
    assert m.stage_checkpoint.latest(tmp_path)[1]["step"] == 10
    with pytest.raises(m.stability.Stop, match="stopped"):
        m.paired_session.Session(tmp_path, *pair(m), reviewer=evaluate, resume_run=True)


def test_failed_handoff_and_probe_corruption_do_not_publish(
    short: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    m = short

    def review_ok(p: Path, sha: str, scope: str) -> Any:
        return dict(sha256=sha, scores=review(m.review_rules, scope, 0.25))

    def degraded(heads: Any) -> Any:
        return confidence(m.fixed_probe, 0.47)

    with pytest.raises(ValueError, match="mismatched"):
        m.paired_session.Session(tmp_path / "bad", *pair(m), reviewer=incomplete)
    run = m.paired_session.Session(tmp_path / "good", *pair(m), reviewer=review_ok)
    monkeypatch.setattr(m.fixed_probe, "assess", degraded)
    with pytest.raises(m.stability.Stop, match="retention"):
        advance(run, 0)
    assert m.stage_checkpoint.latest(tmp_path / "good")[1]["step"] == 0


def test_double_damage_uses_only_an_explicit_third_generation(short: Any, tmp_path: Path) -> None:
    m = short
    ck = m.stage_checkpoint

    def inspect(p: Path, sha: str, scope: str) -> Any:
        return dict(sha256=sha, scores=review(m.review_rules, scope, 0.3))

    def restored() -> Any:
        return m.paired_session.Session(
            tmp_path, *pair(m), reviewer=inspect, resume_run=True, older=True
        )

    run = m.paired_session.Session(tmp_path, *pair(m), reviewer=inspect)
    for i in range(3):
        advance(run, i)
    with pytest.raises(ValueError, match="newer intact"):
        restored()
    ck.latest(tmp_path)[0].write_bytes(b"damaged current")
    with pytest.raises(ValueError, match="newer intact"):
        restored()
    ck.latest(tmp_path, previous=True)[0].write_bytes(b"damaged previous")
    with pytest.raises(ValueError, match="digest"):
        m.paired_session.Session(tmp_path, *pair(m), reviewer=inspect, resume_run=True)
    again = restored()
    assert again.cursor == 4
    advance(again, 1)
    assert ck.latest(tmp_path)[1]["step"] == 4
    assert ck.latest(tmp_path, previous=True)[1]["step"] == 2
    advance(again, 2)
    assert ck.latest(tmp_path, older=True)[1]["step"] == 2


def test_recovery_rejects_an_unreported_synthetic_alarm(short: Any, tmp_path: Path) -> None:
    m = short

    def inspect(p: Path, sha: str, scope: str) -> Any:
        return dict(sha256=sha, scores=review(m.review_rules, scope, 0.44))

    run = m.paired_session.Session(
        tmp_path,
        *pair(m),
        reviewer=inspect,
    )
    advance(run, 0)
    marker = deepcopy(run.monitor.marker)
    marker["synthetic"][-1]["scores"]["binary"] -= 0.05
    with pytest.raises(m.stability.Stop, match="synthetic validation"):
        m.on_track.verify(marker, "A", 2)
    states = {name: run.windows[k].trainer.net.state_dict() for k, name in m.on_track.HEADS.items()}
    at_zero = deepcopy(run.monitor.marker)
    at_zero["synthetic"].pop()
    with pytest.raises(m.stability.Stop, match="fast review"):
        m.on_track.verify(at_zero, "A", 0, states=states)


def test_all_256_fixed_problems_are_distinct_and_sealed(
    modules: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    import hashlib
    from collections import Counter

    p = modules.fixed_probe
    first = torch.random.get_rng_state()
    identities: set[str] = set()
    counts: Counter[tuple[int, str]] = Counter()
    for n, task, x, y in p.prepare():
        assert 0 < p.context_size(n) <= 48000
        assert 0 < n - p.context_size(n) <= 12000
        assert x.size()[1:] == (n, 8)
        assert tuple(y.size()) == tuple(x.shape[:2])
        assert x.dtype == torch.float32
        assert x.isfinite().all()
        assert y.isfinite().all()
        counts[n, task] += len(y)
        for t in x:
            identities.add(hashlib.sha256(t.numpy().tobytes()).hexdigest())
    assert len(identities) == sum(counts.values()) == 256
    assert set(counts) == {(n, t) for n in (1024, 4096, 10240, 60000) for t in p.TASKS}
    assert [sum(counts[n, t] for n in p.COUNTS) for t in p.TASKS] == [86, 85, 85]
    assert [sum(counts[n, t] for t in p.TASKS) for n in p.COUNTS] == [180, 52, 18, 6]
    assert torch.equal(first, torch.random.get_rng_state())
    monkeypatch.setattr(p, "SEAL", "different")
    with pytest.raises(ValueError, match="changed"):
        p.prepare()
    p._prepare.cache_clear()


def test_synthetic_assessment_preserves_the_training_graph_and_rng(
    modules: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    p = modules.fixed_probe
    engines, _ = pair(modules)
    heads = {k: w.trainer.net.train() for k, w in engines.items()}
    examples: list[tuple[int, str, torch.Tensor, torch.Tensor]] = []
    for task in p.TASKS:
        x, y = p.sample(1024, task, 0, p.generator(1024, task, 0))
        examples.append((64, task, torch.as_tensor(x[:64])[None], torch.as_tensor(y[:64])[None]))
    monkeypatch.setattr(p, "COUNTS", {64: (1, 1, 1)})
    monkeypatch.setattr(p, "prepare", lambda: examples)
    params = [x for net in heads.values() for x in net.parameters()]
    before = [x.detach().clone() for x in params]
    rng = torch.random.get_rng_state()
    result = p.assess(heads)
    scores = p.verify(result)
    assert scores.keys() == set(p.TASKS)
    assert not p.alarms(result, scores)
    assert torch.equal(torch.random.get_rng_state(), rng)
    assert all(net.training for net in heads.values())
    assert all(torch.equal(v, x) and v.grad is None for v, x in zip(params, before, strict=True))
    with pytest.raises(ValueError, match="evaluation"):
        p.measure(heads)


def test_offline_review_defers_development_until_the_checkpoint_is_closed(
    short: Any, tmp_path: Path
) -> None:
    m = short
    offline = import_module("rehearsal.offline_review")
    ck = m.stage_checkpoint
    calls: list[str] = []

    def evaluate(path: Path, sha: str, scope: str) -> Any:
        assert all(not head.training for head in m.dev_worker.restore(path, sha).values())
        calls.append(scope)
        return dict(sha256=sha, scores=review(m.review_rules, scope, 1.0 / len(calls)))

    first, plans = pair(m)
    with pytest.raises(ValueError, match="defer"):
        m.paired_session.Session(tmp_path, first, plans, defer_reviews=True, reviewer=evaluate)
    session = m.paired_session.Session(tmp_path, first, plans, defer_reviews=True)
    for i in range(3):
        advance(session, i)
    assert [r["step"] for r in session.monitor.marker["synthetic"]] == [0, 2, 4, 6]
    assert [r["step"] for r in session.monitor.marker["requests"]] == [0, 3, 6]
    assert not calls
    assert offline.run(tmp_path, evaluate)["status"] == "PARTIAL"
    assert calls == ["fast", "A", "fast", "fast"]
    second, plans = pair(m)
    session = m.paired_session.Session(tmp_path, second, plans, defer_reviews=True, resume_run=True)
    for i in range(3, 6):
        advance(session, i)
    entry = ck.latest(tmp_path)[1]
    state = import_module("graph_supply.checkpoint_store")._load(tmp_path, previous=False)
    assert state["journal"]["validation"]["complete"]
    assert entry["step"] == 12
    assert len(list(tmp_path.glob("stage-*.pt"))) == 3
    assert not any(
        '"development"' in s for s in (tmp_path / "events.jsonl").read_text().splitlines()
    )
    anchor = dict(classification=0.61, regression=0.52)
    evidence = m.stability.Evidence(
        0.01, 0.35, 68.0, 0.01, True, 1.0, 2.0, True, anchor, anchor, 0.05
    )
    args = dict(source_digest=entry["sha256"], evidence=evidence)
    next_pair, _ = pair(m, "B")
    with pytest.raises(m.stability.Stop, match="review"):
        ck.advance_pair(tmp_path, next_pair, **args)
    result = offline.run(tmp_path, evaluate)
    assert calls == ["fast", "A", "fast", "fast", "fast", "fast", "A"]
    assert result["status"] == "PASS"
    assert result["checkpoint"] == entry["sha256"]
    assert ck.latest(tmp_path)[1] == entry
    assert offline.run(tmp_path, incomplete) == result
    ck.advance_pair(tmp_path, next_pair, **args)
    assert next_pair[True].trainer.review_required
    assert torch.equal(
        next(second[True].trainer.net.parameters()), next(next_pair[True].trainer.net.parameters())
    )
    marker = import_module("graph_supply.deferred")
    for changed in (
        dict(checkpoint="0" * 64),
        dict(results=result["results"][:-1]),
        dict(results=[*result["results"][:-1], dict(result["results"][-1], sha256="0" * 64)]),
        dict(status="PARTIAL"),
        dict(raw=[]),
    ):
        with pytest.raises((ValueError, m.stability.Stop), match="review|receipt"):
            marker.approved(state, entry["sha256"], {**result, **changed})


def test_offline_review_keeps_synthetic_alarms_inline(
    short: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    m = short
    first, plans = pair(m)
    run = m.paired_session.Session(tmp_path, first, plans, defer_reviews=True)

    def degraded(heads: Any) -> Any:
        return confidence(m.fixed_probe, 0.2)

    monkeypatch.setattr(m.fixed_probe, "assess", degraded)
    with pytest.raises(m.stability.Stop, match="retention"):
        advance(run, 0)
    assert run.stopped
    assert m.stage_checkpoint.latest(tmp_path)[1]["step"] == 0
