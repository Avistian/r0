"""Local verification for course_runs."""

import json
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
    return import_module("course_runs")


def test_count_shared_models_only_once_and_preserve_failed_attempts(study: ModuleType) -> None:
    report = study.resources(DOC, ("10000", "native45", "history-nine", "typed"))
    all_runs = report["combined"]
    assert all_runs["runs"] == 8
    assert all_runs["total_views"] == 320000
    assert all_runs["exports"] == 28
    assert all_runs["attempts"] == 34
    assert all_runs["rejected"] == 1
    assert all_runs["partial"] == 5
    assert all_runs["no_progress"] == 1
    assert all_runs["measured_views"] == 296000
    assert all_runs["modeled_total_usd"] == "67.49653616"
    graph = report["populations"]["typed"]
    assert graph["measured_views"] == 78000
    assert graph["modeled_total_usd"] == "11.91115344"
    assert graph["views_per_second"] == pytest.approx(13.85, abs=0.1)
    assert graph["peak_gib"] == pytest.approx(9.02047, abs=0.0001)
    assert len(report["hashes"]) == 8
    with pytest.raises(ValueError, match="populations"):
        study.resources(DOC, ("10000", "10000"))
    with pytest.raises(FileNotFoundError):
        study.resources(DOC / "course")


@pytest.mark.parametrize(
    ("field", "replacement", "error"),
    [
        ("start", 501, "segment"),
        ("cpu_replay", -0.75, "monitor"),
        ("measured_tables", 20000, "measured"),
        ("staging_seconds", -1, "measured"),
        ("tables_per_second", 36, "measured"),
        ("peak_gib", float("nan"), "measured"),
        ("modeled_usd", "2.0", "reservation"),
        ("modeled_usd", "1.5", "total"),
    ],
)
def test_reject_inconsistent_resource_evidence(
    study: ModuleType, field: str, replacement: object, error: str
) -> None:
    result = json.loads((DOC / "paper-v2-typed-a-learning-10000.json").read_bytes())
    result["reservations"][1][field] = replacement
    with pytest.raises(ValueError, match=error):
        study.check_run(result, "typed", "a")


def test_replay_requires_the_entire_trajectory(study: ModuleType) -> None:
    run = json.loads((DOC / "paper-v2-typed-a-learning-10000.json").read_bytes())
    assert len(study.check_run(run, "typed", "a")) == 2
    with pytest.raises(ValueError, match="seed"):
        study.check_run(run, "typed", "b")
    with pytest.raises(ValueError, match="trajectory"):
        study.check_run(dict(run, curve=run["curve"][:-1]), "typed", "a")
    twice = dict(run, reservations=run["reservations"] * 2)
    with pytest.raises(ValueError, match="segment"):
        study.check_run(twice, "typed", "a")
    short = dict(run, reservations=run["reservations"][:-1])
    with pytest.raises(ValueError, match="exports"):
        study.check_run(short, "typed", "a")
