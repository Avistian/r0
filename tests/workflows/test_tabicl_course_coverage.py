"""Local verification for course_coverage."""

import sys
from importlib import import_module
from pathlib import Path
from types import ModuleType

import pytest

DOC = Path(__file__).parents[2] / "docs/verification/issue367/tabicl"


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
    return import_module("course_coverage")


def test_exposures_compare_training_windows_with_dev_datasets(study: ModuleType) -> None:
    base = DOC
    records = {
        key: study.read(base / f"task-inputs-{key}.json") for key in ("a", "b", "fresh", "real")
    }
    old = study.pooled(records["a"], records["b"])
    assert old["binary"]["tables"] == 7092
    assert old["binary"]["below_20pct"] == 806
    assert old["binary"]["categorical_below_20pct"] == 32
    assert old["binary"]["categorical_tables"] == 244
    assert old["binary"]["known_category_tables"] == 4316
    fresh = records["fresh"]
    true = records["real"]
    study.validate(fresh["tasks"], 40000, balanced=True)
    study.validate(true["tasks"], 48, real=True)
    assert true["tasks"]["binary"]["tables"] == 29
    assert fresh["tasks"]["binary"]["tables"] == 13336
    true["tasks"]["binary"]["categorical_below_20pct"] = 17
    with pytest.raises(ValueError, match="impossible"):
        study.validate(true["tasks"], 48, real=True)
    records["b"]["seed"] = records["a"]["seed"]
    with pytest.raises(ValueError, match="seeds"):
        study.pooled(records["a"], records["b"])


def test_packed_counts_must_match_physical_exposure(study: ModuleType) -> None:
    tables = study.read(DOC / "task-inputs-fresh.json")
    groups = tables["tasks"]
    profile = {
        task: dict(typed=group["categorical_tables"] // 4, wide=group["wide_above_64"] // 4)
        for task, group in groups.items()
    }
    study.confirm(groups, tables["all"], profile)
    for field in ("queries", "with_unseen_level", "above_256_levels", "categorical_features"):
        wrong = dict(tables["all"])
        wrong[field] += 1
        with pytest.raises(ValueError, match="inconsistent packed"):
            study.confirm(groups, wrong, profile)
    profile["binary"]["typed"] -= 1
    with pytest.raises(ValueError, match="physical"):
        study.confirm(groups, tables["all"], profile)


def test_unchanged_reference_coverage_is_required(study: ModuleType) -> None:
    root = DOC
    historical = study.read(root / "walk-study.json")
    contexts = study.read(root / "walk-real.json")
    result = study.hits(historical, contexts, "fresh")
    assert result["classification"] == pytest.approx(0.64445862)
    assert result["context"] == pytest.approx(0.64814453)
    historical["coverage"]["fresh"]["panels"] = 31
    with pytest.raises(ValueError, match="coverage"):
        study.hits(historical, contexts, "fresh")


def test_publication_requires_selection_identity(study: ModuleType, tmp_path: Path) -> None:
    book = import_module("course_book")
    with pytest.raises(ValueError, match="catalog"):
        book.build(DOC, coverage=tmp_path)
    for selected, confirmed in ((3, 4), (2, 1)):
        measurement = dict(selected=selected, third=4, confirmed=confirmed)
        row = dict(tables=3334, useful=measurement, hard=measurement)
        checks = {"stability": {"blend": {"binary": row}}}
        profile = {"binary": {"useful": 3, "hard": 3}}
        with pytest.raises(ValueError, match="difficulty"):
            study.replicability(checks, "blend", profile)
