"""Verify the boundary between the local development evaluator and the A100 learner."""

import json
import sys
from importlib import import_module
from pathlib import Path
from typing import Any

import pytest
import torch


@pytest.fixture
def modules(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setattr(sys, "path", ["scripts", "scripts/mixture366", *sys.path])
    return import_module("rehearsal.runtime")


def test_review_does_not_send_development_tables_to_the_worker(
    tmp_path: Path, modules: Any
) -> None:
    root = tmp_path / "cache"
    root.mkdir()
    x = tmp_path / "review.pt"
    states = {name: {"value": torch.ones(2)} for name in modules.on_track.HEADS.values()}
    weights = modules.on_track.fingerprint(states)
    modules.on_track._commit(x, dict(stage="A", step=0, weights=weights, states=states))
    sha = modules.on_track.file_digest(x)
    (root / "fast.json").write_text(json.dumps(dict(weights="wrong", scores={})))
    with pytest.raises(ValueError, match="weights"):
        modules.cached(root, x, sha, "fast")
    (root / "fast.json").write_text(json.dumps(dict(weights=weights, scores=dict(raw=[1, 2]))))
    with pytest.raises(ValueError, match="unexpected development"):
        modules.cached(root, x, sha, "fast")


def test_no_crossing_rehearsal_boundaries_without_the_correct_source(
    tmp_path: Path, modules: Any
) -> None:
    with pytest.raises(ValueError, match="missing parent"):
        modules.predecessors(tmp_path, "B", 0, [])
    with pytest.raises(ValueError, match="missing parent"):
        modules.predecessors(tmp_path, "A", 10000, [])
    assert not modules.predecessors(tmp_path, "A", 0, [])[0].seen


def test_compute_excludes_validation_and_uses_actual_dimensions(modules: Any) -> None:
    series = modules.plan.chain("C", 0, 1)
    g = series.groups[0]
    row = dict(
        gid=0,
        rows=g.rows,
        width=g.width,
        count=len(g.slots),
        classification=True,
        stepped=True,
        wait_s=0.25,
        input_s=0.2,
        transfer_s=0.05,
        finished=15.0,
        train_s=4.75,
        model_s=1.75,
        peak_gib=10,
    )
    r = modules.metrics([row], series)
    assert r["wait"] == pytest.approx(0.125)
    assert r["queue_s"] == pytest.approx(0.2)
    assert r["input_events_100ms"] == 1
    assert r["model_s"] == pytest.approx(1.75)
    assert r["compute_mfu"] > r["learner_mfu"] > 0
    assert (
        r["flops"]
        < modules.variable_gpu.summarize([row], 10, case=series.cases[0], groups=series.groups)[
            "flops"
        ]
    )


def test_curve_refresh_checks_reused_snapshots(tmp_path: Path, modules: Any) -> None:
    from unittest.mock import Mock

    curve = import_module("rehearsal.review")
    source = tmp_path / "weights.pt"
    states = {name: {"value": torch.ones(2)} for name in modules.on_track.HEADS.values()}
    weights = modules.on_track.fingerprint(states)
    modules.on_track._commit(source, dict(stage="A", step=9, weights=weights, states=states))
    sha = modules.on_track.file_digest(source)
    (tmp_path / "A.json").write_text(json.dumps(dict(weights="wrong", sha256=sha, scores={})))
    callback = Mock()
    with pytest.raises(ValueError, match="snapshot"):
        curve.score(source, "A", callback)
    callback.assert_not_called()


def test_step_zero_loads_the_exact_reviewed_untrained_weights(tmp_path: Path, modules: Any) -> None:
    plan = modules.plan
    torch_cpu = torch.device("cpu")
    _, windows = plan.create("C", plan.inventory("C"), torch_cpu)
    path = tmp_path / "init.pt"
    fingerprint = modules.write_initial(windows, path)
    sha = modules.on_track.file_digest(path)
    p = next(windows[True].trainer.net.parameters())
    initial = p.detach().clone()
    with torch.no_grad():
        p.add_(1)
    with pytest.raises(ValueError, match="digest"):
        modules.load_initial(windows, path, "b" * 64, fingerprint)
    with pytest.raises(ValueError, match="weights"):
        modules.load_initial(windows, path, sha, "f" * 64)
    assert not torch.equal(p, initial)
    modules.load_initial(windows, path, sha, fingerprint)
    assert torch.equal(p, initial)


def test_publication_keeps_referenced_generations_including_step_zero(
    tmp_path: Path, modules: Any
) -> None:
    src = tmp_path / "local"
    dest = tmp_path / "cloud"
    (src / "reviews").mkdir(parents=True)
    (src / "reviews" / "index.json").write_text("{}")
    (src / "events.jsonl").write_text("start\n")
    slots: list[dict[str, str]] = []
    for i in range(2):
        f = src / f"stage-{i}.pt"
        f.write_text(f"weights {i}")
        slots.append(dict(name=f.name, sha256=modules.on_track.file_digest(f)))
    (src / "latest.json").write_text(
        json.dumps(dict(current=slots[1], previous=slots[0], older=None))
    )
    modules.publish(src, dest)
    assert modules.checkpoint_store.latest(dest)[1] == slots[1]
    assert modules.checkpoint_store.latest(dest, previous=True)[1] == slots[0]
    (dest / "stage-0.pt").write_text("corrupted")
    modules.publish(src, dest)
    assert modules.checkpoint_store.latest(dest, previous=True)[1] == slots[0]


def test_stop_preserves_diagnostics_without_creating_a_new_parent(
    tmp_path: Path, modules: Any
) -> None:
    from types import SimpleNamespace

    learners = {key: torch.nn.Linear(2, 1) for key in (False, True)}
    windows = {
        k: SimpleNamespace(step=17, tables=513, pending=0, trainer=SimpleNamespace(net=net))
        for k, net in learners.items()
    }
    parent = tmp_path / "A"
    parent.mkdir()
    index = parent / "latest.json"
    index.write_text("unchanged")
    job = tmp_path / "stopped"
    job.mkdir()
    modules.quarantine(job, windows, "A", 1026)
    note = json.loads((job / "stopped.json").read_bytes())
    assert note["cursor"] == 1026
    assert note["stage"] == "A"
    assert note["step"] == 34
    assert not (job / "latest.json").exists()
    assert index.read_text() == "unchanged"
    assert note["sha256"] == modules.on_track.file_digest(job / "stopped.pt")
    saved = torch.load(job / "stopped.pt", map_location="cpu", weights_only=True)
    assert "heads" not in saved
    assert "journal" not in saved
    assert note["weights"] == modules.on_track.fingerprint(saved["states"])
    assert torch.equal(saved["states"]["regression"]["weight"], learners[False].weight)

    with torch.no_grad():
        learners[True].weight.fill_(float("nan"))
    with pytest.raises(ValueError, match="nonfinite"):
        modules.quarantine(tmp_path, windows, "A", 1026)
    assert not (tmp_path / "stopped.pt").exists()


@pytest.mark.parametrize(
    ("stage", "cursor", "committed"),
    [("A", 170000, 170000), ("B", 2400, 983600), ("C", 2400, 1000000)],
)
def test_progress_tracks_consumed_tables_across_restarts_and_stages(
    modules: Any, stage: str, cursor: int, committed: int
) -> None:
    text = modules.progress(stage, cursor, cursor - 3)
    assert f"processed_tables={committed}/1000000" in text
    assert f"optimizer_tables={committed - 3}" in text
    assert f"progress_pct={committed / 10000:.2f}" in text
    with pytest.raises(ValueError, match="invalid"):
        modules.progress(stage, cursor, cursor + 1)
