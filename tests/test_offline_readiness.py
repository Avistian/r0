"""Saved-task readiness retains failed requests and uses context-only probability scores."""

import importlib.util
import json
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from r0.modules import generation as g
from r0.modules import priors as p

ROOT = Path(__file__).resolve().parents[1]
HERE = ROOT / "scripts" / "offline_task_readiness"


def load(name: str):
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_auroc_uses_probabilities_and_query_values_cannot_change_report():
    x = torch.linspace(-2, 2, 256, dtype=torch.float64).reshape(-1, 1)
    y = (x[:, 0] > 0).long()
    task = p.TrainingTask(
        "binary",
        "episode",
        "binary",
        "{}",
        "{}",
        x,
        y,
        y,
        None,
        torch.arange(224),
        torch.arange(224, 256),
        ("negative", "positive"),
    )
    probe = load("probe")
    report = probe.measure(task, 128, 64, 3)
    assert report["models"]["linear"]["auroc"] == 1
    assert report["models"]["lightgbm"]["auroc"] > 0.95
    assert len(report["models"]["linear"]["probabilities"]) == 64
    changed_x, changed_y = task.inputs.clone(), task.targets.clone()
    changed_x[task.query_indices] = 99999
    changed_y[task.query_indices] = 0
    assert probe.measure(replace(task, inputs=changed_x, targets=changed_y), 128, 64, 3) == report


def test_constant_holdout_r2_is_undefined_even_when_float_mean_rounds():
    result = load("probe").score_regression(np.full(64, 0.15), np.arange(64) / 100)
    assert result["r2"] is None
    assert result["r2_reason"] == "constant_holdout"


def test_failed_saved_request_keeps_denominator_and_gallery_slot(tmp_path: Path):
    task = p.generate_task(
        p.LinearRecipe(rows=96, context_rows=80, features=2, signal_features=2, active_features=2),
        seed=3,
        task_id=7,
    )
    g.save_group(tmp_path / "task.zip", [(7, task)], max_bytes=1_000_000)
    manifest = tmp_path / "request.json"
    manifest.write_text(
        json.dumps(
            {
                "version": "offline-readiness-request-v1",
                "tasks": [
                    {"id": "saved", "archive": "task.zip", "task_id": 7},
                    {"id": "missing", "archive": "missing.zip", "task_id": 8},
                ],
            }
        )
    )
    out = tmp_path / "report"
    result = subprocess.run(
        [
            sys.executable,
            str(HERE / "run.py"),
            "--manifest",
            str(manifest),
            "--out",
            str(out),
            "--train-rows",
            "32",
            "--holdout-rows",
            "16",
        ],
        env={**os.environ, "PYTHONPATH": str(ROOT / "src")},
        capture_output=True,
        text=True,
    )
    assert result.returncode == 1
    summary = json.loads((out / "summary.json").read_text())
    assert summary["requested"] == 2
    assert summary["reported"] == 1
    assert summary["failed"] == 1
    assert summary["gallery"]["requested"] == 2
    assert summary["gallery"]["available"] == 1
    assert "missing.zip" in (out / "tasks" / "missing.json").read_text()
    assert len(json.loads((out / "gallery.json").read_text())) == 2
