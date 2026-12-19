"""Frozen context-length and local development checks for the shared transformer."""

import json
import sys
from importlib import import_module
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from r0.modules import model
from r0.modules.episodes import CompactPredictorView, Feature

sys.path.insert(0, str(Path(__file__).parents[2] / "scripts"))
transfer = import_module("mixture367.tabicl_transfer")
trainer = import_module("mixture367.tabicl_train")


def test_only_complete_bound_inference_artifacts_can_enter_replay(tmp_path: Path) -> None:
    spec = dict(profile="cpu", task="shared", seed=11, batch=1, steps=1, mixture="native")
    net = trainer.build(spec, "cpu")
    manifest = dict(training=[dict(identity="a")])
    plan = dict(
        spec=spec,
        train_order=trainer.training_order(manifest["training"]),
        schedule_sha256=transfer.mixture_schedule.digest(manifest),
    )
    path = tmp_path / "checkpoint.pt"
    fingerprint = model.weight_fingerprint(net)
    state = dict(plan=plan, model=net.state_dict(), fingerprint=fingerprint, step=1)
    torch.save(state, path)
    (tmp_path / "schedule.json").write_text(json.dumps(manifest))
    model.save_tabicl(net, tmp_path / "inference.npz")
    loaded, schedule, metadata = transfer.load_run(tmp_path)
    assert model.weight_fingerprint(loaded) == fingerprint == metadata["fingerprint"]
    assert schedule == manifest
    torch.save(dict(state, step=0), path)
    with pytest.raises(ValueError, match="completed"):
        transfer.load_run(tmp_path)
    torch.save(dict(state, model=trainer.build(dict(spec, seed=12), "cpu").state_dict()), path)
    with pytest.raises(ValueError, match="weights"):
        transfer.load_run(tmp_path)
    torch.save(state, path)
    (tmp_path / "schedule.json").write_text("{}")
    with pytest.raises(ValueError, match="schedule"):
        transfer.load_run(tmp_path)


def test_paired_regression_uses_one_scale_and_fixed_query_ids(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    record = dict(identity="sample", arm="native", source_sha256="b" * 64)
    changed = ""

    def sample(root: Path, row: dict[str, str], context: int, queries: int) -> Any:
        assert row == record
        assert root == tmp_path
        assert queries == 1
        ids = [str(i) for i in range(context)]
        target = 2.0
        query = "q"
        if context == 4:
            if changed == "context":
                ids[0] = "changed"
            if changed == "query":
                query = "changed"
            if changed == "label":
                target = 3.0
        view = CompactPredictorView(
            "regression",
            (Feature("x", "continuous"),),
            np.zeros((context + 1, 1), dtype=np.float32),
            np.ones((context + 1, 1), dtype=np.uint8),
            (),
            (*ids, query),
            context,
            tuple(float(i) for i in range(context)),
            (),
            None,
        )
        return view, (target,)

    def predict(view: CompactPredictorView) -> model.Prediction:
        zero = torch.zeros(1, 1)
        return model.Prediction(
            view.query_ids, (), zero, zero, target_scale=1.0 if view.context_count == 2 else 4.0
        )

    monkeypatch.setattr(transfer, "sample", sample)
    result = transfer.paired_context(predict, tmp_path, record, 2, 4, 1)
    for k in ("short", "long", "shuffled", "constant"):
        assert result[k] == 0.5
    for mutation in ("context", "query", "label"):
        changed = mutation
        with pytest.raises(ValueError, match="identical scored queries"):
            transfer.paired_context(predict, tmp_path, record, 2, 4, 1)


def test_development_scoring_rejects_an_incomplete_panel(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def empty_panel(path: Path) -> tuple[()]:
        assert path == transfer.PANEL
        return ()

    monkeypatch.setattr(transfer.comparison, "arena_panel", empty_panel)
    with pytest.raises(ValueError, match="incomplete"):
        transfer.development(None, tmp_path)
