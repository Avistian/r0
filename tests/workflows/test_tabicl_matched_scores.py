"""Local verification for matched_scores."""

import sys
from importlib import import_module
from pathlib import Path
from types import ModuleType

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
