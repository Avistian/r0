"""Local verification for training_trace."""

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
    return import_module("training_trace")


def line(step: int, norm: float = 1.0, elapsed: float = 6.0) -> str:
    return (
        f"stage=training step={step}/10000 loss=0.25 pinball_per_quantile=0.1 "
        f"cross_entropy=0.3 grad_norm={norm} elapsed={elapsed} peak_gib=3.0"
    )


def test_keep_only_saved_updates(study: ModuleType):
    text = "\n".join(["stage=training start", line(1), line(16, 11), line(32, 90)])
    sampled, abandoned = study.parse(text, 0, 20)
    assert list(sampled) == [1, 16]
    assert sampled[16]["grad_norm"] == 11
    assert abandoned == 1
    assert study.parse(line(5000, 80), 4992, 5000)[0][5000]["grad_norm"] == 80


@pytest.mark.parametrize(
    "text",
    [
        line(1),
        line(1) + "\n" + line(16) + "\n" + line(16),
        line(1) + "\n" + line(16, float("nan")),
        line(1) + "\n" + line(16, elapsed=4),
        line(1) + "\n" + line(4) + "\n" + line(16),
        line(1) + "\n" + line(16).replace("peak_gib", "watts"),
    ],
)
def test_incomplete_or_corrupt_samples_are_not_zeroes(study: ModuleType, text: str):
    with pytest.raises(ValueError, match="invalid|incomplete"):
        study.parse(text, 0, 16)


def test_log_reader_records_only_exact_consecutive_copies(study: ModuleType) -> None:
    text = "\n".join([line(1), line(16), line(16), line(32)])
    unique, repeated = study.progress_lines(text)
    assert repeated == [16]
    assert list(study.parse(unique, 0, 32)[0]) == [1, 16, 32]
    for other in [line(16, 5), "unrelated\n" + line(16), line(16) + " "]:
        changed, copies = study.progress_lines("\n".join([line(1), line(16), other]))
        assert copies == []
        with pytest.raises(ValueError, match="duplicate"):
            study.parse(changed, 0, 16)


def test_logged_loss_averages_tables_since_last_validation(study: ModuleType):
    sample = study.parse(line(1), 0, 1)[0][1]
    study.check_loss(sample, 3, 1)
    with pytest.raises(ValueError, match="loss"):
        study.check_loss(sample, 1, 3)
    del sample["pinball_per_quantile"]
    with pytest.raises(ValueError, match="loss"):
        study.check_loss(sample, 3, 1)
    study.check_loss(dict(sample, loss=0.3), 4, 0)


def test_boundaries_do_not_bias_periodic_sample(study: ModuleType):
    records = [
        dict(step=i, grad_norm=g, max_features=w, peak_gib=3.0)
        for i, g, w in [(1, 50, 180), (16, 12, 12), (32, 9.5, 96), (5000, 70, 180)]
    ]
    total = study.summarize(records)
    assert total["periodic"] == 2
    assert total["above_10"] == 1
    assert total["wide"] == 1
    assert total["above_10_wide"] == 0
    assert total["maximum_periodic"] == 12
    assert total["halfway"] == 70
    assert total["above_10_steps"] == [16]


def test_check_task_weights_against_schedule_and_checkpoints(study: ModuleType):
    c = dict(identity="a", task_type="binary", source_sha256="X", sha256="Y", active=9)
    r = dict(c, identity="b", task_type="regression", active=104)
    training = [c, r, c, c] * 10000
    curve = [dict(macro=0.25)] * 21
    events = [
        dict(
            step=i * 500,
            training_loss=0.25,
            training_counts=dict(cross_entropy=1500, pinball_per_quantile=500),
            training_means=dict(cross_entropy=0.3, pinball_per_quantile=0.1),
            balanced_validation=dict(macro=0.25),
        )
        for i in range(21)
    ]
    kept = {i: dict(loss=0.25, cross_entropy=0.3, pinball_per_quantile=0.1) for i in (5000, 5008)}
    study.reconcile(training, {"a": c, "b": r}, events, curve, kept)
    assert kept[5000]["regression_views"] == 500
    assert kept[5008]["classification_views"] == 24
    assert kept[5008]["max_features"] == 104
    with pytest.raises(ValueError, match="training index"):
        study.reconcile(training, {"a": c, "b": dict(r, sha256="Z")}, events, curve, kept)
    events[-1]["training_loss"] = 0.3
    with pytest.raises(ValueError, match="loss"):
        study.reconcile(training, {"a": c, "b": r}, events, curve, kept)
    events[-1]["training_loss"] = 0.25
    events[-1]["balanced_validation"] = dict(macro=float("nan"))
    with pytest.raises(ValueError, match="training window"):
        study.reconcile(training, {"a": c, "b": r}, events, curve, kept)
