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
