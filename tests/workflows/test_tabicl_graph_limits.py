"""Check feature collisions and extreme targets in the synthetic learner inputs."""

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


def test_query_matches_are_by_value_not_row_id_or_multiplicity(limits: ModuleType) -> None:
    check = import_module("check_graph_values")
    # First two rows differ by signed zero. The query matches both with different
    # labels. The 3 and 4 are distinct raw inputs that collide after packing.
    raw = np.array([[0, -0.0], [0, 0.0], [1, 0], [3, 0], [4, 0], [1, 0], [0, 0], [5, 0]])
    view = SimpleNamespace(values=raw, context_targets=("a", "b", "b", "a"))
    packed = raw.astype(np.float32)
    packed[4, 0] = 3
    result = check.row_overlap(view, ("b", "b", "a", "b"), packed)
    assert result["raw_matching_queries"] == 2
    assert result["raw_unanimous_correct"] == 1
    assert result["raw_conflicting_support"] == 1
    assert result["encoded_matching_queries"] == 3
    assert result["encoded_unanimous_correct"] == 1
    assert result["encoded_conflicting_support"] == 1
    assert result["new_matching_queries"] == result["views_new_matches"] == 1
    assert raw[4, 0] == 4
    assert np.signbit(raw[0, 1])
    packed[6, 0] = -1
    with pytest.raises(ValueError, match="same raw"):
        check.row_overlap(view, ("b", "b", "a", "b"), packed)


def test_actual_clipping_can_produce_new_matching_rows(limits: ModuleType) -> None:
    from r0.modules.episodes import CompactPredictorView, Feature

    check = import_module("check_graph_values")
    x = np.zeros((1024, 1), dtype=np.float32)
    x[0] = 50
    x[768] = 100
    view = CompactPredictorView(
        "regression",
        (Feature("x", "continuous"),),
        x,
        np.ones(x.shape, dtype=np.uint8),
        (),
        tuple(map(str, range(1024))),
        768,
        (1.0,) + (0.0,) * 767,
    )
    targets = (1.0,) + (0.0,) * 255
    stats = check.inspect_window(check.encoder(), view, targets)
    assert stats["raw_matching_queries"] == stats["raw_unanimous_correct"] == 255
    assert stats["encoded_matching_queries"] == stats["encoded_unanimous_correct"] == 256
    assert stats["new_matching_queries"] == 1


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
    for level, count in (("tables", 1), ("windows", 4), ("packed", 4)):
        e = result["distinct_targets"][level]
        assert e["two_values"] == e["ten_or_fewer"] == count
        assert e["minimum"] == e["maximum"] == 2
    assert result["distinct_targets"]["collapsed_to_two"] == 0
    with pytest.raises(ValueError, match="source"):
        limits.summarize("other", values, [context], [entry] * 4)
    with pytest.raises(ValueError, match="counts"):
        limits.summarize("training-digest", values, [context], [entry] * 3)
    counts["query_targets_beyond_10sd"] = 0
    with pytest.raises(ValueError, match="counts"):
        limits.summarize("training-digest", values, [context], [entry] * 4)


def test_counts_regression_support_values_before_and_after_normalization(
    limits: ModuleType,
) -> None:
    labels = (1.0, 7.0) * 384
    view = SimpleNamespace(task_type="regression", context_targets=labels)
    original = limits.window(view, [77.0] * 256)
    altered = limits.window(view, list(range(256)))
    assert original["distinct"] == altered["distinct"] == 2
    assert original["packed_distinct"] == altered["packed_distinct"] == 2
    x = np.arange(768, dtype=np.float32)
    view.context_targets = tuple(x.tolist())
    varied = limits.window(view, [1.0] * 256)
    assert varied["packed_distinct"] == varied["distinct"] == 768
    counts = limits.support_counts([dict(distinct=n) for n in (2, 9, 10, 11, 512)], "distinct")
    assert counts["two_values"] == 1
    assert counts["ten_or_fewer"] == 3


def test_regression_counts_preserve_identity_across_four_windows(limits: ModuleType) -> None:
    levels = import_module("target_support")
    labels = np.full(3072, 1.0, dtype=np.float64)
    labels[0] = 2.0
    labels[1] = 1.0 + 1e-10
    view = SimpleNamespace(task_type="regression", classes=(), context_targets=tuple(labels))
    original, windows = levels.partition(view)
    assert original == dict(values=3, fp32=2)
    assert len(windows) == 4
    assert sum(r["fp32"] == 2 for r in windows) == 1
    assert sum(r["fp32"] == 1 for r in windows) == 3
    view.task_type = "binary"
    with pytest.raises(ValueError, match="regression"):
        levels.partition(view)
