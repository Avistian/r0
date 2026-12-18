"""Local verification for course_overlap."""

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
    return import_module("course_overlap")


def problem(key: str, payload: str, permutation: tuple[int, int] = (1, 0)) -> dict[str, object]:
    return dict(
        source_sha256=key,
        sha256=payload,
        task_type="binary",
        class_order=list(permutation),
        vocabulary="declared",
    )


def test_different_choices_can_reuse_a_source(study: ModuleType):
    a, b, c, d = (problem(k, k) for k in "abcd")
    first = [a, b, c, d]
    second = [a, problem("b", "b", (0, 1)), problem("c", "x"), problem("e", "e")]
    report = study.compare(first, second, corrected=True)
    assert report["sources"] == 3
    assert report["files"] == 2
    assert report["ordered"] == 1
    assert report["same_position"] == 1
    assert report["unchanged_batches"] == 0
    assert report["ordered_by_task"] == dict(binary=1, multiclass=0, regression=0)


def test_same_data_may_move_to_a_different_update(study: ModuleType):
    rows = [problem(k, k) for k in "abcdefgh"]
    report = study.compare(rows, rows[4:] + rows[:4], corrected=True)
    assert report["ordered"] == 8
    assert report["same_position"] == 0
    assert report["unchanged_batches"] == 0
    assert study.compare(rows, rows, corrected=True)["unchanged_batches"] == 2


def test_keep_the_older_vocabulary_separate(study: ModuleType):
    rows = [problem(k, k) for k in "abcd"]
    original = [dict(sha256=k, source_sha256=k, task_type="binary") for k in "abcd"]
    assert study.compare(original, rows, corrected=False) == dict(sources=4, files=4)
    with pytest.raises(ValueError, match="order"):
        study.compare(original, rows, corrected=True)


def test_regression_has_no_label_order(study: ModuleType):
    rows = [dict(source_sha256=k, sha256=k, task_type="regression") for k in "abcd"]
    report = study.compare(rows, rows, corrected=True)
    assert report["ordered"] == 4
    assert report["ordered_by_task"]["regression"] == 4


def test_overlap_counts_are_for_distinct_tables(study: ModuleType):
    rows = [problem(k, k) for k in "abcd"]
    with pytest.raises(ValueError, match="distinct"):
        study.compare([*rows[:-1], rows[0]], rows, corrected=True)
    with pytest.raises(ValueError, match="distinct"):
        study.compare([*rows[:-1], problem("d", "a")], rows, corrected=True)
    with pytest.raises(ValueError, match="four"):
        study.compare(rows, rows[:3], corrected=True)


@pytest.mark.parametrize("order", [[1, 1], [True, False], [1, 0, 2], []])
def test_malformed_class_order_cannot_match(study: ModuleType, order: list[int]):
    rows = [problem(k, k) for k in "abcd"]
    invalid = [*rows[:-1], dict(rows[-1], class_order=order)]
    with pytest.raises(ValueError, match="order"):
        study.compare(rows, invalid, corrected=True)


def test_reorder_same_positions_into_different_batches(study: ModuleType):
    first = [problem(k, k) for k in "abcdefgh"]
    second = [*first[:6], problem("z", "z"), problem("y", "y")]
    order = [list(range(8)), [0, 1, 2, 6, 4, 5, 3, 7]] * 2
    a = dict(tables=first, order=order)
    b = dict(tables=second, order=order)
    report = study.visits(a, b, corrected=True)
    assert report["same_position"] == 6
    assert report["unchanged_batches_by_visit"] == [1, 0, 1, 0]
    with pytest.raises(ValueError, match="permutations"):
        study.visits(a, dict(b, order=order[::-1]), corrected=True)
    changed = [problem("x", "x", (0, 1)), *second[1:]]
    with pytest.raises(ValueError, match="matched slot"):
        study.visits(a, dict(b, tables=changed), corrected=True)


def test_refuse_changed_schedule_archives(study: ModuleType, tmp_path: Path):
    from zipfile import ZipFile

    path = tmp_path / "fake.zip"
    with ZipFile(path, "x") as archive:
        for name in (
            "SHA256SUMS",
            "recipe.json",
            "README.md",
            "course_stream.py",
            "36701.json",
            "36702.json",
        ):
            archive.writestr(name, "{}")
    with pytest.raises(ValueError, match="changed training"):
        study.read(path)
    with pytest.raises(ValueError, match="six conditions"):
        study.analyze([])
