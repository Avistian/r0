"""Local verification for matched_scores."""

import sys
from importlib import import_module
from pathlib import Path
from types import ModuleType
from unittest.mock import Mock

import pytest


@pytest.fixture
def study(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    root = Path(__file__).parents[2]
    paths = [
        "docs/verification/issue367/tabicl",
        "scripts/mixture366",
        "scripts/mixture367",
        "scripts",
    ]
    monkeypatch.setattr(sys, "path", [*(str(root / p) for p in paths), *sys.path])
    return import_module("matched_scores")


def test_fixed_exposure_and_schedule_come_from_the_same_run(study: ModuleType) -> None:
    coverage = dict(
        tables=40000,
        queries=10240000,
        context_rows=30720000,
        binary=13336,
        multiclass=13332,
        regression=13332,
    )
    baseline = dict(
        training_counts={"500": {"cross_entropy": 1331, "pinball_per_quantile": 669}},
        steps_with_task={"classification": 9873, "regression": 8058},
        coverage=coverage,
        seed=36701,
    )
    plan = dict(
        **baseline,
        index_sha256="training",
        publication_sha256="publication",
        physical=10000,
        diagnostic_only=True,
        schedule_sha256="schedule",
    )
    study.check_windows(plan, baseline, 36701, "training", "publication")
    for key, changed in (
        ("index_sha256", "other"),
        ("publication_sha256", "other"),
        ("physical", 9000),
        ("seed", 36702),
        ("steps_with_task", {}),
        ("training_counts", {}),
        ("coverage", dict(coverage, binary=13335)),
    ):
        broken = dict(plan, **{key: changed})
        with pytest.raises(ValueError, match="exposure"):
            study.check_windows(broken, baseline, 36701, "training", "publication")


def test_separate_checkpoints_even_for_identical_metrics(study: ModuleType) -> None:
    datasets = [{"did": 1, "error": 0.1}]
    meta = dict(spec={"steps": 10000}, schedule_sha256="p", fingerprint="w")
    run = dict(spec={"steps": 10000}, schedule="p", exports={10000: "w"})
    study.linked(meta, datasets, datasets, run, 10000)
    for field in ("fingerprint", "schedule_sha256", "spec", "step"):
        with pytest.raises(ValueError, match="replay"):
            study.linked(dict(meta, **{field: "other"}), datasets, datasets, run, 10000)
    with pytest.raises(ValueError, match="replay"):
        study.linked(meta, datasets, [{"did": 1, "error": 0.2}], run, 10000)


@pytest.mark.parametrize(
    ("context", "classes", "truth", "error"),
    [
        (("A", "A", "A", "B"), ("A", "B"), ("B", "A"), 0.625),
        (("B", "A", "A", "B"), ("C", "B", "A"), ("C",), 1.5),
        ((-1.0, 1.0), (), (3.0, 4.0), 12.5**0.5),
    ],
)
def test_replay_checks_the_actual_constant_even_with_consistent_saved_predictions(
    study: ModuleType,
    context: tuple[object, ...],
    classes: tuple[str, ...],
    truth: tuple[object, ...],
    error: float,
) -> None:
    from types import SimpleNamespace

    view = SimpleNamespace(context_targets=context, classes=classes)
    study.check_constant(view, truth, error)
    for changed in (error * 1.01, float("nan"), -error):
        with pytest.raises(ValueError, match="constant"):
            study.check_constant(view, truth, changed)


def test_extra_graph_comparison_uses_the_same_published_pair(
    study: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import json
    from unittest.mock import Mock

    scoring = import_module("score_graphs")
    comparisons = import_module("graph_contrast")
    path = tmp_path / "selected"
    path.mkdir()
    raw = json.dumps({"seal": "original"})
    (path / "audit.json").write_text(raw)
    frozen = Mock(return_value={"receipt": "verified"})
    training = Mock(return_value=("paper-v2-search-b", {"exports": {10000: "digest"}}))
    monkeypatch.setattr(study.freeze, "read_seal", frozen)
    monkeypatch.setattr(study, "training", training)
    assert scoring.checkpoint(tmp_path, "paper-v2-search-b")[0] == "digest"
    frozen.assert_called_once_with(tmp_path / "frozen", "original")
    training.assert_called_once_with(tmp_path, {"receipt": "verified"}, "original", "search", "b")
    for mix in ("blend", "more", "pair", "search"):
        family = f"paper-v2-{mix}"
        pairs = comparisons.pairs([family, "paper-v2-typed", "paper-v2-10000"])
        assert [ref for cand, ref, _ in pairs if cand == family] == [
            "paper-v2-10000",
            "paper-v2-typed",
        ]
    frozen.side_effect = ValueError("changed synthetic search")
    with pytest.raises(ValueError, match="changed synthetic search"):
        scoring.checkpoint(tmp_path, "paper-v2-pair-a")
    with pytest.raises(ValueError, match="graph comparison"):
        scoring.checkpoint(tmp_path, "cpu-v2-pair-a")


@pytest.mark.parametrize("field", ["categorical", "predictors", "missing", "boosted_tree"])
def test_scoring_recomputes_each_slice_and_the_tree_control(
    study: ModuleType, monkeypatch: pytest.MonkeyPatch, field: str
) -> None:
    actual = dict(categorical=False, predictors=16, missing=False, boosted_tree=0.25, simple=0.38)
    changed = {**actual, field: 1}
    recorded = dict(protocol="diagnostic-tree-tail-254-v1", rows=[changed])
    monkeypatch.setattr(study.comparison, "arena_panel", Mock(return_value=[1]))
    table = Mock()
    monkeypatch.setattr(study.comparison, "arena_table", Mock(return_value=table))
    control = Mock(return_value=actual)
    monkeypatch.setattr(import_module("check_reference"), "controls", control)
    monkeypatch.setattr(study, "check_constant", Mock())
    monkeypatch.setattr(study.official_reference, "dataset", Mock(return_value=({}, None)))
    monkeypatch.setattr(study, "development", Mock())
    with pytest.raises(ValueError, match="control"):
        study.replay(None, recorded, [{}], [{}], {})
    control.assert_called_once_with(table)
