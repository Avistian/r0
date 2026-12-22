"""Cross-check paired gains without resampling the two splits as independent datasets."""

import json
import sys
from importlib import import_module
from pathlib import Path
from typing import Any

import pytest


@pytest.fixture
def paired(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setattr(sys, "path", ["scripts", "scripts/mixture366", *sys.path])
    return import_module("rehearsal.paired")


def panel() -> list[dict[str, Any]]:
    tasks = ["binary", "binary", "multiclass", "regression"]
    return [
        dict(task=task, number=i, split=s, identity=f"{i}-{s}", relative_loss=1.0)
        for i, task in enumerate(tasks)
        for s in (0, 1)
    ]


def test_splits_stay_paired_and_tasks_get_equal_weight(paired: Any) -> None:
    a, b = panel(), panel()
    for row, diff in zip(b, [-1, 0, 0, -1, 0, 0, 0, 0.25], strict=True):
        row["relative_loss"] += diff
    results = {r["task"]: r for r in paired.contrast(a, b)}
    assert results["binary"]["datasets"] == 2
    for key in ("lower", "delta", "upper"):
        assert results["binary"][key] == -0.5
        assert results["macro"][key] == pytest.approx((-0.5 + 0.125) / 3)
    assert [results["macro"][k] for k in ("better", "tied", "worse")] == [2, 1, 1]


def test_pairs_are_reproducible_across_input_orders(paired: Any) -> None:
    a, b = panel(), panel()
    b[0]["relative_loss"] = 0.5
    b[3]["relative_loss"] = 1.75
    result = paired.contrast(a, b)
    assert result == paired.contrast(a[::-1], b)
    assert result[-1]["lower"] < 0 < result[-1]["upper"]


@pytest.mark.parametrize("defect", ["identity", "duplicate", "missing", "task", "nonfinite"])
def test_changed_panel_or_measurements_stop_comparison(paired: Any, defect: str) -> None:
    a, b = panel(), panel()
    if defect == "identity":
        b[0]["identity"] = "alien"
    if defect == "duplicate":
        b.append(b[0])
    if defect == "missing":
        a.pop()
        b.pop()
    if defect == "task":
        b[0]["task"] = "other"
    if defect == "nonfinite":
        a[0]["relative_loss"] = float("nan")
    with pytest.raises(ValueError, match="split"):
        paired.contrast(a, b)


def test_loss_changes_cannot_silently_replace_a_reference(paired: Any) -> None:
    fields = {"binary": {"log_loss": 0.1, "relative_loss": 0.3}}
    paired.check_fields(fields, fields)
    with pytest.raises(ValueError, match="reproduce"):
        paired.check_fields(fields, {"binary": {"log_loss": 0.2, "relative_loss": 0.3}})
    with pytest.raises(ValueError, match="reproduce"):
        paired.check_fields(fields, {"binary": {"log_loss": 0.1}})


def test_anchor_is_bound_to_both_snapshot_and_weights(tmp_path: Path, paired: Any) -> None:
    root = tmp_path / "initial"
    root.mkdir()
    (root / "A.json").write_text(json.dumps(dict(sha256="snapshot", weights="other")))
    point = dict(
        stage="A", stage_tables=0, tables=0, snapshot_sha256="snapshot", weights_sha256="weights"
    )
    with pytest.raises(ValueError, match="anchor changed"):
        paired.capture(tmp_path, None, point)
