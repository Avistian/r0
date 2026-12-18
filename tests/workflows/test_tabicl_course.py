"""Local verification for course_book."""

import sys
from importlib import import_module
from pathlib import Path
from types import ModuleType
from typing import Any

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
    return import_module("course_book")


def test_the_lesson_bound_to_weights_and_inference_examples(study: ModuleType) -> None:
    data = study.base(study.HERE)
    assert data["lesson"]["condition"] == "v2-10000-a"
    assert data["lesson"]["max_alone_difference"] < 1e-5
    assert len(data["lesson"]["results"]["binary"]["observations"]) == 6
    assert data["controls"]["released"]["macro"] > data["long"]["evaluations"][10000][0]["macro"]
    assert set(data["screen"]["real"]) == {"10000", "native45", "history-nine"}


def test_the_report_cannot_add_a_fourth_query_or_change_the_answers(study: ModuleType) -> None:
    lab = study.base(study.HERE)["lesson"]
    lab["queries"].append(lab["queries"][0])
    with pytest.raises(ValueError, match="example"):
        study.check(lab, lab["fingerprint"])
    lab["queries"].pop()
    lab["results"]["binary"]["observations"][0]["actual"][0] = "unknown"
    with pytest.raises(ValueError, match="example"):
        study.check(lab, lab["fingerprint"])


def test_the_reader_handles_local_data_without_network_or_html_injection(study: ModuleType) -> None:
    source = study.inline({"word": "</script>"})
    assert "<" not in source
    html = study.build(study.HERE)
    assert "<!doctype html>" in html
    assert "data-lesson" in html
    assert "<script src=" not in html
    assert "fetch(" not in html
    assert "__EVIDENCE__" not in html
    assert "0.34301" in html
    assert "0.43225" in html


def test_report_distinguishes_minority_recall_from_accuracy(study: ModuleType) -> None:
    data = study.base(study.HERE)
    original = data["behavior"]["report"]["10000"]["imbalanced"]
    assert original["datasets"] == 16
    assert original["accuracy"] > 0.9
    assert original["rare_recall"] < 0.2
    assert 'id="imbalance"' in study.build(study.HERE)
    original["rare_recall"] += 0.1
    with pytest.raises(ValueError, match="recall|difference"):
        study.check_behavior(data["behavior"])


def test_the_recipe_catalog_must_have_a_matching_seal(study: ModuleType, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="seal"):
        study.build(study.HERE, catalog=tmp_path)
    with pytest.raises(ValueError, match="catalog"):
        study.build(study.HERE, seal="a" * 64)


def test_repeat_needs_both_digests_and_the_original_comparison(
    study: ModuleType, tmp_path: Path
) -> None:
    with pytest.raises(ValueError, match="two digests"):
        study.build(study.HERE, followup=tmp_path, context_digest="a" * 64)
    with pytest.raises(ValueError, match="two digests"):
        study.build(study.HERE, repeat_digest="b" * 64)
    with pytest.raises(ValueError, match="original comparison"):
        study.build(study.HERE, followup=tmp_path, context_digest="a" * 64, repeat_digest="b" * 64)


def test_student_results_must_bind_the_grid_and_the_two_controls(
    study: ModuleType, tmp_path: Path
) -> None:
    with pytest.raises(ValueError, match="catalog"):
        study.build(study.HERE, outcomes=tmp_path, study_digest="a" * 64)
    with pytest.raises(ValueError, match="digest"):
        study.build(study.HERE, outcomes=tmp_path)
    data = study.base(study.HERE)
    outcome: dict[str, Any] = {
        "references": {"released": {"gain": data["controls"]["released"]["macro"]}},
        "decision": {"scores": {"10000": {"macro": 0.34301}}},
        "diagnostics": data["behavior"]["report"],
    }
    with pytest.raises(ValueError, match="control"):
        study.check_outcomes(data, outcome)
    from statistics import fmean

    outcome["decision"]["scores"]["10000"]["macro"] = fmean(
        r["macro"] for r in data["screen"]["real"]["10000"]
    )
    study.check_outcomes(data, outcome)
    outcome["references"]["released"]["gain"] += 0.03
    with pytest.raises(ValueError, match="control"):
        study.check_outcomes(data, outcome)
