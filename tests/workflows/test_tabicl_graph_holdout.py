"""The extra graph panel is separate from all synthetic training inputs."""

import sys
from importlib import import_module
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest
import torch

from r0.modules.episodes import CompactPredictorView, Feature


@pytest.fixture
def panel(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    root = Path(__file__).parents[2]
    paths = ["docs/verification/issue367/tabicl", "scripts/mixture367", "scripts"]
    monkeypatch.setattr(sys, "path", [*(str(root / p) for p in paths), *sys.path])
    return import_module("graph_holdout")


def test_panel_slots_are_distinct_from_pilot_and_training_and_cover_all_windows(
    panel: ModuleType,
) -> None:
    assert [panel.window(s) for s in range(432, 624)] == np.repeat(range(4), 48).tolist()
    assert not set(range(432, 624)).intersection(panel.typed_schedule.addresses())
    for slot in (431, 624, 957):
        with pytest.raises(ValueError, match="address"):
            panel.window(slot)
    accepted: list[tuple[dict[str, str], SimpleNamespace]] = []
    for i in range(432, 624):
        record = {k: f"{k}-{i}" for k in panel.typed_schedule.KEYS}
        accepted.append((record, SimpleNamespace(slot=i)))
    plan = [{"identity": "abc", "source_sha256": "foo", "sha256": "bar"}]
    panel.separate(accepted, plan)
    for k in panel.typed_schedule.KEYS:
        with pytest.raises(ValueError, match="overlap"):
            panel.separate(accepted, [dict(plan[0], **{k: f"{k}-621"})])
    with pytest.raises(ValueError, match="addresses"):
        panel.separate([*accepted[:-1], accepted[0]], plan)


def test_one_query_permutation_preserves_joint_levels_context_labels_and_numeric_inputs(
    panel: ModuleType,
) -> None:
    rows = np.arange(32)
    values = np.column_stack([rows % 7, rows**2, rows % 7 + 1]).astype(np.float32)
    tags = np.tile(np.array([[3, 1, 3]], dtype=np.uint8), (len(rows), 1))
    v = CompactPredictorView(
        "regression",
        (Feature("a", "categorical"), Feature("b", "continuous"), Feature("c", "categorical")),
        values,
        tags,
        tuple(map(str, range(8))),
        tuple(map(str, range(len(rows)))),
        16,
        tuple(map(float, rows[:16])),
    )
    altered = panel.shuffle_queries(v, 782)
    np.testing.assert_array_equal(altered.values[:16], v.values[:16])
    np.testing.assert_array_equal(altered.values[:, 1], v.values[:, 1])
    np.testing.assert_array_equal(altered.tags, v.tags)
    assert altered.context_targets == v.context_targets
    assert altered.row_ids == v.row_ids
    assert altered.strings == v.strings
    assert altered.features == v.features
    shuffled = altered.values[16:, ::2].tolist()
    original = v.values[16:, ::2].tolist()
    assert sorted(shuffled) == sorted(original)
    assert shuffled != original
    expected = np.random.default_rng([36767, 782]).permutation(16)
    np.testing.assert_array_equal(altered.values[16:, ::2], v.values[expected + 16, ::2])
    np.testing.assert_array_equal(panel.shuffle_queries(v, 782).values, altered.values)
    numeric = panel.nominal.graph_codes(v)
    assert panel.shuffle_queries(numeric, 782) is numeric


def test_score_keeps_three_conditions_separate_and_reuses_numeric_controls(
    panel: ModuleType,
) -> None:
    data = np.column_stack((np.arange(12) % 3, np.arange(12))).astype(np.float32)
    tags = np.tile(np.array([[3, 1]], dtype=np.uint8), (12, 1))
    view = CompactPredictorView(
        "regression",
        (Feature("group", "categorical"), Feature("x", "continuous")),
        data,
        tags,
        ("12", "9", "8"),
        tuple(map(str, range(12))),
        6,
        tuple(map(float, range(6))),
    )
    targets = tuple(map(float, range(6)))
    calls: list[int] = []

    def predictor(v: CompactPredictorView) -> SimpleNamespace:
        calls.append(len(v.strings))
        return SimpleNamespace(
            values=torch.tensor(v.values[6:, :1].copy()),
            target_scale=1,
            target_location=0,
            query_ids=v.query_ids,
            classes=v.classes,
        )

    result = panel.score(predictor, view, targets, 56)
    assert calls == [3, 3, 0]
    np.testing.assert_allclose(result["typed"], np.sqrt(4.5))
    assert result["shuffled"] != result["typed"]
    assert result["codes"] > result["typed"]
    calls.clear()
    control = panel.score(predictor, panel.nominal.graph_codes(view), targets, 56)
    assert calls == [0]
    assert control["typed"] == control["shuffled"] == control["codes"] == result["codes"]

    def mismatch(v: CompactPredictorView) -> SimpleNamespace:
        pred = predictor(v)
        pred.query_ids = v.query_ids[::-1]
        return pred

    with pytest.raises(ValueError, match="order"):
        panel.score(mismatch, view, targets, 56)


def test_paired_graph_resampling_holds_seeds_together_within_each_design_cell(
    panel: ModuleType,
) -> None:
    study = import_module("graph_contrast")
    rows = [
        {"task": t, "width": w, "quarters": q, "window": k}
        for t in ("binary", "multiclass", "regression")
        for w in (8, 16, 32, 64)
        for q in range(4)
        for k in range(4)
    ]
    first = np.arange(192, dtype=np.float64) / 192
    change = np.array([int(r["quarters"] != 0) for r in rows]) / 4
    paired = np.stack([first, 2 * change - first])
    all_cells = study.estimate(rows, paired)
    assert all_cells["tables"] == 192
    assert all_cells["mean"] == pytest.approx(3 / 16)
    assert all_cells["interval"] == pytest.approx([3 / 16, 3 / 16])
    assert all_cells["per_seed"] == pytest.approx(list(paired.mean(1)))
    categories = study.estimate(rows, paired, categorical=True)
    assert categories["tables"] == 144
    assert categories["interval"] == pytest.approx([0.25, 0.25])
    with pytest.raises(ValueError, match="cells"):
        study.estimate([*rows[:-1], rows[0]], paired)
    with pytest.raises(ValueError, match="scores"):
        study.estimate(rows, paired[:, :-1])


def test_clean_graph_scores_exclude_repeats_and_balance_tasks(panel: ModuleType) -> None:
    overlap = import_module("graph_overlap")
    examples = [
        dict(task=task, categorical=cat, imbalanced=False, matches=count, diverse=clean)
        for task, cat, count, clean in (
            ("binary", True, 0, True),
            ("binary", True, 0, True),
            ("binary", True, 1, True),
            ("binary", False, 6, False),
            ("multiclass", True, 0, True),
            ("regression", True, 0, True),
        )
    ]
    values = np.array([[0.8, 0.6, -0.5, 0.4, 0.5, 0.0], [1.0, 0.8, -0.1, 0.0, 0.3, 0.0]])
    result = overlap.subset(examples, values, category=False)
    assert result["tables"] == 4
    assert result["per_seed"] == pytest.approx([0.4, 0.4])
    assert result["task"] == pytest.approx(dict(binary=0.8, multiclass=0.4, regression=0))
    assert result["interval"][0] < result["mean"] < result["interval"][1]
    result = overlap.subset(examples, values - values.mean(0), category=True)
    assert result["interval"] == pytest.approx([0.0, 0.0], abs=1e-14)
    examples[-1]["categorical"] = False
    with pytest.raises(ValueError, match="missing task"):
        overlap.subset(examples, values, category=True)
    with pytest.raises(ValueError, match="matched"):
        overlap.subset(examples, values[:, :3], category=False)


def test_two_regression_values_do_not_create_a_binary_task(panel: ModuleType) -> None:
    overlap = import_module("graph_overlap")
    labels = [1] * 98 + [0, 0]
    assert not overlap.imbalanced("regression", labels)
    assert overlap.imbalanced("binary", labels)
    assert not overlap.imbalanced("binary", [1] * 80 + [0] * 20)
    with pytest.raises(ValueError, match="classes"):
        overlap.imbalanced("binary", [1] * 80)


def test_binary_graph_baselines_fit_typed_support_and_score_matched_queries(
    panel: ModuleType,
) -> None:
    controls = import_module("graph_controls")
    codes = np.array([0, 1] * 64, dtype=np.float32)
    ids = tuple(f"r{i}" for i in range(len(codes)))
    labels = tuple("B" if c else "A" for c in codes)
    view = CompactPredictorView(
        "binary",
        (Feature("group", "categorical"),),
        codes[:, None],
        np.full((len(ids), 1), 3, dtype=np.uint8),
        ("23", "5"),
        ids,
        96,
        labels[:96],
        ("A", "B"),
        "declared test",
    )
    fit, predict = controls.members(view)
    assert fit["values"][:2] == [["23"], ["5"]]
    assert fit["row_ids"] == list(ids[:96])
    assert predict["row_ids"] == list(ids[96:])
    assert "targets" not in predict
    actual = controls.score(view, labels[96:], 0.5)
    assert actual["knn"] == pytest.approx(1.0)
    assert actual["linear"] > 0.95
    assert actual["tree"] > 0.95
    reversed_truth = tuple(reversed(labels[96:]))
    wrong = controls.score(view, reversed_truth, 0.5)
    assert wrong["knn"] == pytest.approx(-0.6)
    with pytest.raises(ValueError, match="constant"):
        controls.score(view, reversed_truth, 0.6)


def test_graph_regression_control_uses_same_target_units(panel: ModuleType) -> None:
    controls = import_module("graph_controls")
    row = np.arange(120, dtype=np.float32)
    labels = tuple(float(7 + 4 * (v % 2)) for v in row)
    view = CompactPredictorView(
        "regression",
        (Feature("x", "continuous"),),
        (row % 2)[:, None],
        np.ones((120, 1), dtype=np.uint8),
        (),
        tuple(map(str, range(120))),
        100,
        labels[:100],
    )
    _, _, scale = controls.pack_targets(view, torch.device("cpu"))
    result = controls.score(view, labels[100:], 2.0 / scale)
    assert result["knn"] == pytest.approx(1.0)
    assert result["linear"] > 0.95
    with pytest.raises(ValueError, match="constant"):
        controls.score(view, labels[100:], 2.0)


def test_fixed_source_names_resolve_verified_final_weights_only(
    panel: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    scores = import_module("score_graphs")
    called: list[tuple[Path, str, str, str]] = []

    def record(
        root: Path, scale: str, mix: str, letter: str
    ) -> tuple[None, dict[str, dict[int, str]]]:
        called.append((root, scale, mix, letter))
        return None, {"exports": {5000: "intermediate", 10000: "final"}}

    monkeypatch.setattr(scores, "record", record)
    for mix in ("native45", "history-nine"):
        for seed in ("a", "b"):
            assert scores.checkpoint(tmp_path, f"paper-v2-{mix}-{seed}")[0] == "final"
            assert called[-1] == (tmp_path, "paper", mix, seed)
    for invalid in (
        "paper-v2-history-nine",
        "paper-v2-native45-c",
        "paper-v2-codes-a",
        "cpu-v2-history-nine-a",
        "paper-v2-history-nine-b-step-5000",
    ):
        with pytest.raises(ValueError, match="unexpected graph comparison"):
            scores.checkpoint(tmp_path, invalid)
    assert len(called) == 4


def test_graph_differences_require_the_same_size_and_valid_comparison(
    panel: ModuleType,
) -> None:
    study = import_module("graph_contrast")
    available = [
        "released",
        "paper-v2-history-nine",
        "paper-v2-native45",
        "paper-v2-10000",
        "cpu-v2-typed",
        "cpu-v2-codes",
    ]
    assert list(study.pairs(available)) == [
        ("paper-v2-history-nine", "paper-v2-10000", "10000"),
        ("paper-v2-native45", "paper-v2-10000", "10000"),
        ("cpu-v2-typed", "cpu-v2-codes", "codes"),
    ]
    assert not list(study.pairs(["paper-v2-typed", "cpu-v2-10000"]))
