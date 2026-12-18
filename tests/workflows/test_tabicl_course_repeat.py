"""An instructor can replay the follow-up from the public grid and anonymous errors."""

import csv
import hashlib
import io
import json
import sys
from importlib import import_module
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest

DOC = Path(__file__).parents[2] / "docs/verification/issue367/tabicl"


@pytest.fixture
def lesson(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    monkeypatch.setattr(sys, "path", [str(DOC), *sys.path])
    return import_module("course_repeat")


def test_a_grid_can_be_rechecked_without_assuming_the_old_digest(lesson: ModuleType) -> None:
    base = DOC / "recipe-catalog"
    sealed = json.loads((base / "sealed.json").read_bytes())["search"]
    original = sealed["selected"]
    raw = b"".join((base / name).read_bytes() for name in lesson.catalog.parts())
    rows = lesson.catalog.checked_rows(raw)
    ranked = sorted(rows.values(), key=lambda r: (-r["score"], r["key"]))
    summary = dict(
        grid_sha256=sealed["grid_sha256"],
        originally_selected=original["key"],
        original_score=original["score"],
        replay_score=original["score"],
        replay_rank=1,
        eligible=72,
        replay_violations=[],
        leaders=[dict(key=r["key"], score=r["score"]) for r in ranked[:5]],
    )
    result = lesson.compare_grid(raw, rows, summary)
    assert result["top_five_shared"] == 5
    assert result["pairs_reversed"] == 0
    assert result["sensitivity"]["selected"] == original["key"]
    with pytest.raises(ValueError, match="rank"):
        lesson.compare_grid(raw, rows, dict(summary, replay_rank=2))
    broken = raw.replace(b'"score":0.', b'"score":1.', 1)
    assert raw != broken
    with pytest.raises(ValueError, match="scoring"):
        lesson.compare_grid(
            broken, rows, dict(summary, grid_sha256=hashlib.sha256(broken).hexdigest())
        )
    with pytest.raises(ValueError, match="digest"):
        lesson.compare_grid(raw + b" ", rows, summary)


def test_anonymous_repeat_keeps_the_rows_and_seeds_aligned(lesson: ModuleType) -> None:
    first = io.StringIO()
    second = io.StringIO()
    a = csv.writer(first, lineterminator="\n")
    b = csv.writer(second, lineterminator="\n")
    columns = [f"{name}_{letter}" for name in lesson.replay.NAMES for letter in "ab"]
    a.writerow(["number", "task", "constant", "tree", "released", *columns])
    b.writerow(["number", "task", "repeat_a", "repeat_b"])
    i = 0
    for task, count in lesson.replay.TASKS.items():
        for _ in range(count):
            i += 1
            a.writerow([i, task, 1, 1, 1, *([1] * 12)])
            b.writerow([i, task, 0.5 if task == "binary" else 1, 1])
    raw = first.getvalue().encode()
    followup = second.getvalue().encode()
    result = lesson.compare_errors(raw, followup, "search")
    np.testing.assert_allclose(result["vs_control"]["per_seed"], [1 / 9, 0])
    np.testing.assert_allclose(result["vs_original"]["interval"], [1 / 18, 1 / 18])
    assert not result["repeated_direction"]
    measured = dict(final=result["final"], followup=result)
    lesson.confirm(result, measured)
    actual = result["vs_control"]
    np.testing.assert_allclose(actual["task_intervals"]["binary"], [1 / 6, 1 / 6])
    for changed in (
        dict(actual, task_intervals={**actual["task_intervals"], "binary": [0, 1]}),
        dict(actual, wins_every_seed=1),
    ):
        fake = dict(measured, followup=dict(result, vs_control=changed))
        with pytest.raises((AssertionError, ValueError)):
            lesson.confirm(result, fake)
    for bad in (
        followup.replace(b"1,binary", b"1,regression", 1),
        followup.replace(b"1,binary", b"2,binary", 1),
        followup.replace(b"0.5", b"nan", 1),
        followup.replace(b"repeat_a", b"repeat_b"),
    ):
        with pytest.raises(ValueError, match="repeat"):
            lesson.compare_errors(raw, bad, "search")


def test_a_repeat_cannot_substitute_the_replay_leader(lesson: ModuleType) -> None:
    grid = {
        "first": dict(index_sha256="repeat", violations=[]),
        "other": dict(index_sha256="new-best", violations=[]),
    }
    info = dict(search=dict(originally_selected="first"))
    result = dict(choice="search", ranking=list(lesson.replay.NAMES))
    recorded = dict(carry_forward="search", ranking=list(lesson.replay.NAMES))
    lesson.check_choice(result, recorded, info, grid, "repeat")
    for choice, index in (("search", "new-best"), ("pair", "repeat")):
        with pytest.raises(ValueError, match="choice|index"):
            lesson.check_choice(result, dict(recorded, carry_forward=choice), info, grid, index)
    grid["first"]["violations"] = ["wide"]
    with pytest.raises(ValueError, match="index"):
        lesson.check_choice(result, recorded, info, grid, "repeat")


def test_reader_binds_the_original_policy_if_the_synthetic_winner_changed(
    lesson: ModuleType,
) -> None:
    primary = dict(
        seal="bank",
        split="development",
        diagnostic_only=True,
        panel_sha256="same",
        seeds=[36701, 36702],
        decision=dict(carry_forward="search"),
    )
    study = dict(
        primary_sha256="primary",
        original_seal="bank",
        split="development",
        diagnostic_only=True,
        panel_sha256="same",
        seeds=[36701, 36702],
        selected="search",
    )
    first = dict(sources=5231, files=5104, same_position=23)
    other = dict(sources=3786, files=3650, same_position=15)
    info = dict(
        search=dict(originally_selected="first", leaders=[dict(key="second")]),
        overlap=dict(search=other, original_policy=first, more=other),
    )
    assert lesson.check_link(primary, "primary", study, info, first) == first
    with pytest.raises(ValueError, match="overlap"):
        lesson.check_link(primary, "primary", study, info, other)
    for changed in (
        dict(panel_sha256="different"),
        dict(seeds=[36702, 36701]),
        dict(selected="more"),
        dict(primary_sha256="later"),
        dict(original_seal="later"),
        dict(diagnostic_only=False),
    ):
        with pytest.raises(ValueError, match="primary"):
            lesson.check_link(primary, "primary", dict(study, **changed), info, first)
    info = dict(info, search=dict(originally_selected="first", leaders=[dict(key="first")]))
    assert lesson.check_link(primary, "primary", study, info, other) == other
    same = dict(sources=10000, files=10000, same_position=10000)
    for bad in (dict(first, sources=1), dict(first, files=0), dict(first, same_position=-1), same):
        different = dict(info, overlap=dict(search=bad))
        with pytest.raises(ValueError, match="overlap"):
            lesson.check_link(primary, "primary", study, different, bad)
