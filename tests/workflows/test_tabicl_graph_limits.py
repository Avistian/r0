"""Raw context FP32 reduction and model-scale targets need different checks."""

import json
import sys
from importlib import import_module
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest


@pytest.fixture
def limits(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    root = Path(__file__).parents[2]
    paths = ["docs/verification/issue367/tabicl", "scripts/mixture367", "scripts"]
    monkeypatch.setattr(sys, "path", [*(str(root / p) for p in paths), *sys.path])
    return import_module("graph_limits")


def test_reduction_can_overflow_with_every_square_finite(limits: ModuleType) -> None:
    y = np.array([-1e18, 1e18] * 1536, dtype=np.float32)
    assert np.isfinite(np.square(y)).all()
    assert np.isfinite(np.mean(np.square(y), dtype=np.float64))
    with pytest.raises(ValueError, match="reduction"):
        limits.context(y)
    with pytest.raises(ValueError, match="individual squared"):
        limits.context(y * 100)
    actual = limits.context(y / 1e4)
    assert actual["max_abs"] == pytest.approx(1e14)
    assert actual["bound_ratio"] == pytest.approx(3072 * 4e28 / 3.402823e38)


def test_counts_extreme_queries_on_support_scale(limits: ModuleType) -> None:
    view = SimpleNamespace(task_type="regression", context_targets=(1.0, 5.0) * 384)
    result = limits.window(view, [3.0] * 252 + [-17.0, -19.0, 203.0, 213.0])
    assert result["above10"] == 3
    assert result["above100"] == 1
    assert result["scale"] == 2.0
    assert result["context_max"] == 1.0
    assert result["query_max"] == 105.0
    with pytest.raises(ValueError, match="nonfinite normalized"):
        limits.window(view, [3.0] * 255 + [1e55])


def test_audit_preserves_small_values(limits: ModuleType, tmp_path: Path) -> None:
    path = tmp_path / "report.json"
    values = limits.context([-2e-6, 2e-6] * 1536)
    limits.save(path, values)
    assert 0 < json.loads(path.read_bytes())["bound_ratio"] == values["bound_ratio"]
    with pytest.raises(FileExistsError):
        limits.save(path, values)


def test_reconciles_source_and_counts_with_full_packing(limits: ModuleType) -> None:
    context = limits.context([1.0, 5.0] * 1536)
    view = SimpleNamespace(task_type="regression", context_targets=(1.0, 5.0) * 384)
    entry = limits.window(view, [3.0] * 255 + [-25.0])
    counts = dict(
        views=4,
        queries=1024,
        query_targets_beyond_10sd=4,
        query_targets_beyond_100sd=0,
    )
    values = dict(
        source_sha256="training-digest",
        split="synthetic training",
        diagnostic_only=True,
        tasks={"regression": counts},
    )
    result = limits.summarize("training-digest", values, [context], [entry] * 4)
    assert result["queries"] == 1024
    with pytest.raises(ValueError, match="source"):
        limits.summarize("other", values, [context], [entry] * 4)
    with pytest.raises(ValueError, match="counts"):
        limits.summarize("training-digest", values, [context], [entry] * 3)
    counts["query_targets_beyond_10sd"] = 0
    with pytest.raises(ValueError, match="counts"):
        limits.summarize("training-digest", values, [context], [entry] * 4)
