"""Local verification for matched_rank."""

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
    return import_module("matched_rank")


def _panel() -> list[dict[str, object]]:
    tasks = ["binary"] * 29 + ["regression"] * 12 + ["multiclass"] * 7
    return [
        dict(
            task=t,
            did=i,
            categorical=i % 2 == 0,
            missing=i < 11,
            predictors=128 if i >= 41 else 8,
            imbalanced=i < 16,
        )
        for i, t in enumerate(tasks)
    ]


def _scores(value: float) -> list[list[float]]:
    return [[value] * 48 for _ in range(2)]


def test_the_task_guard_can_overrule_the_highest_score(study: ModuleType) -> None:
    candidate = [[0.10] * 29 + [-0.021] * 12 + [0.05] * 7 for _ in range(2)]
    scores = {k: _scores(0.0) for k in study.NAMES}
    scores.update(typed=candidate, more=_scores(0.02))
    outcome = study.rank(_panel(), scores)
    assert outcome["empirical"] == "typed"
    assert outcome["carry_forward"] == "more"
    assert outcome["clear"] is False
    top = outcome["scores"]["typed"]
    assert top["macro"] == pytest.approx((0.10 - 0.021 + 0.05) / 3)
    assert top["below_guard"] == ["regression"]
    assert top["slices"]["imbalanced"]["datasets"] == 16
    assert top["slices"]["wide"]["gain"] == pytest.approx(0.05)
    assert len(outcome["contrasts"]) == 15


def test_only_all_pairs_and_both_seeds_can_establish_a_win(study: ModuleType) -> None:
    scores = {k: _scores(0.0) for k in study.NAMES}
    scores["search"] = _scores(0.1)
    outcome = study.rank(_panel(), scores)
    assert outcome["clear"] is True
    assert outcome["carry_forward"] == "search"
    assert outcome["contrasts"][0]["bonferroni"]["comparisons"] == 15
    scores["blend"] = [[0.11] * 48, [0.01] * 48]
    outcome = study.rank(_panel(), scores)
    assert outcome["clear"] is False
    assert outcome["carry_forward"] == "search"
    del scores["blend"]
    outcome = study.rank(_panel(), scores)
    assert outcome["clear"] is False
    assert outcome["missing"] == ["blend"]
    assert outcome["contrasts"][0]["bonferroni"]["comparisons"] == 15


def test_a_positive_point_estimate_with_an_uncertain_difference_is_provisional(
    study: ModuleType,
) -> None:
    scores = {k: _scores(0.0) for k in study.NAMES}
    scores["pair"] = [[0.9] + [0.0] * 47 for _ in range(2)]
    outcome = study.rank(_panel(), scores)
    assert outcome["empirical"] == "pair"
    assert outcome["clear"] is False
    assert outcome["contrasts"][0]["bonferroni"]["interval"][0] == 0.0


def test_a_tie_prefers_the_stronger_weaker_seed_then_the_original(study: ModuleType) -> None:
    scores = {"10000": [[0.0] * 48, [0.5] * 48], "blend": _scores(0.25)}
    assert study.rank(_panel(), scores)["carry_forward"] == "blend"
    scores["10000"] = _scores(0.25)
    assert study.rank(_panel(), scores)["carry_forward"] == "10000"


def test_sensitivity_changes_only_when_the_decisive_table_is_absent(study: ModuleType) -> None:
    import numpy as np

    scores = {"10000": _scores(0.0), "typed": _scores(0.0)}
    for seed in range(2):
        scores["typed"][seed][0] = 0.9
    result = study.rank(_panel(), scores)
    trial = result["sensitivity"]
    assert trial["omit_one"]["carry_forward"] == {"10000": 1, "typed": 47}
    draws = np.random.default_rng(36709).integers(29, size=(10000, 29))
    empty = int((draws != 0).all(axis=1).sum())
    assert trial["resample"]["empirical"] == {"10000": empty, "typed": 10000 - empty}
    assert trial["resample"]["carry_forward"] == trial["resample"]["empirical"]
    assert trial["each_dataset"]["typed"] == pytest.approx(0.9 / 48)
    assert result["scores"]["typed"]["macro"] == pytest.approx(0.9 / 87)


def test_each_resample_reapplies_the_task_guard(study: ModuleType) -> None:
    scores = {"10000": _scores(0.0), "typed": _scores(0.25)}
    scores["typed"] = [[0.25] * 29 + [-0.3] + [0.0] * 11 + [0.25] * 7 for _ in range(2)]
    trial = study.rank(_panel(), scores)["sensitivity"]
    assert trial["omit_one"]["empirical"] == {"typed": 48}
    assert trial["omit_one"]["carry_forward"] == {"10000": 47, "typed": 1}
    assert 0 < trial["resample"]["carry_forward"]["typed"] < 10000


def test_two_points_exactly_is_inside_the_task_guard(study: ModuleType) -> None:
    candidate = [[0.08] * 29 + [0.03] * 12 + [0.08] * 7 for _ in range(2)]
    outcome = study.rank(_panel(), {"10000": _scores(0.05), "typed": candidate})
    assert outcome["scores"]["typed"]["below_guard"] == []
    assert outcome["carry_forward"] == "typed"


@pytest.mark.parametrize("defect", ["seed", "dataset", "control", "nonfinite", "outside"])
def test_inputs_are_paired_and_complete(study: ModuleType, defect: str) -> None:
    scores = {"10000": _scores(0.0), "typed": _scores(0.01)}
    panel = _panel()
    if defect == "seed":
        scores["typed"].pop()
    elif defect == "dataset":
        panel[-1] = panel[-2]
    elif defect == "control":
        del scores["10000"]
    elif defect == "nonfinite":
        scores["typed"][1][-1] = float("nan")
    else:
        scores["extra"] = _scores(0.1)
    with pytest.raises(ValueError, match="control|datasets|complete"):
        study.rank(panel, scores)
