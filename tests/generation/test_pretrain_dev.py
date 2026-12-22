"""Report Skill and ROC from the exact predictions the CPU gate scores."""

import json
import sys
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest


@pytest.fixture
def cpu(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setattr(sys, "path", ["scripts", "scripts/mixture366", *sys.path])
    return import_module("rehearsal.dev_metrics")


def test_diagnostics_use_one_forward_per_split(cpu: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    dev = cpu.dev_worker.dev_panel
    calls: list[int] = []

    def fixture(*args: Any) -> Any:
        for i, task in enumerate(("binary", "multiclass", "regression")):
            truth = (0, 1, 2) if i == 1 else (0, 1)
            view = SimpleNamespace(
                classes=truth if i != 2 else (),
                context_targets=truth,
                context_count=len(truth),
                task_type=task,
            )
            for split in (0, 1):
                yield (
                    i,
                    split,
                    SimpleNamespace(
                        predictor_view=lambda v=view: v,
                        query_targets=truth,
                        episode_id=f"{i}-{split}",
                    ),
                )

    def predict(net: Any, view: Any) -> Any:
        calls.append(len(view.classes))
        return {0: [0.0, 1.0], 2: [[20, 0], [0, 20]], 3: [[20, 0, 0], [0, 20, 0], [0, 0, 20]]}[
            calls[-1]
        ]

    def restore(*args: Any) -> dict[bool, int]:
        return {True: 1, False: 2}

    def summarize(rows: Any, scope: str) -> dict[str, str]:
        return dict(scope=scope)

    def validate(*args: Any) -> float:
        return 0.0

    monkeypatch.setattr(cpu.dev_worker, "restore", restore)
    monkeypatch.setattr(dev, "episodes", fixture)
    monkeypatch.setattr(dev, "predict", predict)
    monkeypatch.setattr(dev, "summarize", summarize)
    monkeypatch.setattr(cpu.dev_worker.review_rules, "validate", validate)
    packet = cpu.score(None, None, "a" * 64, "fast")
    assert calls == [2, 2, 3, 3, 0, 0]
    assert set(packet) == {"sha256", "scores", "diagnostics"}
    assert packet["scores"]["scope"] == "fast"
    details = packet["diagnostics"]
    assert details["skill"] == pytest.approx(1.0)
    assert details["binary_auc"] == 1.0
    assert details["multiclass_auc"] == 1.0
    assert details["minority_recall"] == 1.0


def test_development_report_separates_scope_and_rejects_rebinding(
    cpu: Any, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    meta = dict(step=0, sha256="b" * 64)
    cls = dict(log_loss=0.25, normalized_accuracy=0.8)
    scores = dict(
        scope="fast",
        datasets=9,
        context_cap=2048,
        splits=2,
        seconds=4.0,
        by_task=dict(binary=cls, multiclass=cls, regression=dict(rmse=0.2, r2=0.46)),
        loss=0.7,
    )
    record = dict(scores=scores, sha256=meta["sha256"])
    detail = dict(
        skill=0.4,
        binary_skill=0.3,
        multiclass_skill=0.4,
        regression_skill=0.5,
        binary_auc=0.82,
        multiclass_auc=0.81,
        minority_recall=None,
        constant_classifier_splits=1,
    )
    curve = cpu.Curve(tmp_path, "C", "c" * 64)
    curve.add(meta, record, detail)
    curve.add(meta, record, None)
    printed = capsys.readouterr().out
    assert printed.count("source=development") == 1
    for field in (
        "source=development",
        "phase=C",
        "scope=fast",
        "step=0",
        "context_cap=2048",
        "datasets=9",
        "skill=0.40000",
        "binary_auc=0.82000",
        "multiclass_auc=0.81000",
        "r2=0.46000",
        "minority_recall=na",
        "constant_classifier_splits=1",
        "relative_loss=0.70000",
    ):
        assert field in printed
    saved = json.loads(curve.path.read_bytes())
    assert len(saved["reviews"]) == 1
    assert saved["checkpoint"] == "c" * 64
    assert saved["reviews"][0]["skill"] == 0.4
    second = dict(step=5000, sha256="d" * 64)
    curve.add(second, dict(record, sha256=second["sha256"]), dict(detail, skill=0.46))
    line = capsys.readouterr().out
    assert "skill_delta=+0.06000" in line
    assert "skill_baseline_step=0" in line
    with pytest.raises(ValueError, match="different"):
        curve.add(meta, dict(record, scores=dict(scores, loss=0.6)), None)
