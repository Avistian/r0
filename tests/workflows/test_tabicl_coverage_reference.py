"""The earlier synthetic comparison and the new learner inputs have different roles."""

import sys
from importlib import import_module
from pathlib import Path
from types import ModuleType

import pytest


@pytest.fixture
def walk(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    root = Path(__file__).parents[2]
    paths = [
        "docs/verification/issue367/tabicl",
        "scripts/mixture366",
        "scripts/mixture367",
        "scripts",
    ]
    monkeypatch.setattr(sys, "path", [*(str(root / p) for p in paths), *sys.path])
    return import_module("walkthrough_reference")


def test_catalogue_counts_require_five_tables_in_the_correct_bin(walk: ModuleType) -> None:
    targets = {
        "TabArena": [(3, (1, 2)), (3, (1, 2)), (3, (1, 4)), (3, (0, 2))],
        "CC18": [(2, (1, 0)), (2, (1, 1))],
    }
    row = {"features": {"width": 8, "missing": 0.0}, "classes": 2}
    assert walk.catalogue_counts([row] * 8, 4, targets) == {"TabArena": 0, "CC18": 0}
    assert walk.catalogue_counts([row] * 8, 5, targets) == {"TabArena": 2, "CC18": 1}
    with pytest.raises(ValueError, match="sample"):
        walk.catalogue_counts([row] * 8, 9, targets)


def test_reference_audit_preserves_primary_and_lower_deciles(walk: ModuleType) -> None:
    row = {"clf": 0.85, "reg": 0.8, "clf_q10": 0.85, "reg_q10": 0.8}
    assert walk.pass_shape(row)
    for k in row:
        assert not walk.pass_shape(dict(row, **{k: row[k] - 0.000001}))
    with pytest.raises(ValueError, match="coverage"):
        walk.pass_shape(dict(row, clf_q10=float("nan")))


def test_repeated_or_mismatched_comparison_inputs_fail(walk: ModuleType) -> None:
    row = {"accepted": True, "identity": "a", "task": "regression", "sha256": "one"}
    other = dict(row, identity="b", sha256="two")
    walk.disjoint([row, other], {"prior"})
    for key in ("identity", "sha256"):
        with pytest.raises(ValueError, match="repeated"):
            walk.disjoint([row, dict(other, **{key: row[key]})], set())
    with pytest.raises(ValueError, match="overlap"):
        walk.disjoint([row, other], {"two"})


def test_training_draw_is_bound_to_physical_sources_and_tasks(walk: ModuleType) -> None:
    study = import_module("walkthrough_study")
    first = dict(identity="a", source_sha256="x", sha256="p", task_type="multiclass")
    second = dict(identity="b", source_sha256="y", sha256="q", task_type="regression")
    a = dict(first, effective="binary", task="classification", accepted=True)
    b = dict(second, effective="regression", task="regression", accepted=True)
    study.check_draw([a, b], [dict(first, effective="binary"), second], set())
    with pytest.raises(ValueError, match="overlap"):
        study.check_draw([a, b], [dict(first, effective="binary"), second], {"x"})
    with pytest.raises(ValueError, match="task"):
        study.check_draw([a, b], [first, second], set())
    with pytest.raises(ValueError, match="physical"):
        study.check_draw(
            [a, dict(b, source_sha256="x")],
            [dict(first, effective="binary"), dict(second, source_sha256="x")],
            set(),
        )
    with pytest.raises(ValueError, match="incomplete"):
        study.check_draw([a], [first, second], set())


def test_real_descriptors_use_only_feature_rows_and_keep_missingness(walk: ModuleType) -> None:
    real = import_module("walkthrough_real")
    values = [(None, "z", 1.0), (None, "a", None), (None, "z", 2.0)]
    row, empty = real.describe(values, (False, True, False))
    assert empty == 1
    assert row["width"] == 3
    assert row["missing"] == pytest.approx(4 / 9)
    assert row["categorical"] == 1
    assert real.describe(values[::-1], (False, True, False))[0] == pytest.approx(row)
    with pytest.raises(ValueError, match="schema"):
        real.describe(values, (True, False))


def test_difficulty_uses_distinct_rows_and_keeps_unseen_classes(walk: ModuleType) -> None:
    import numpy as np

    probes = import_module("contrast_probes")
    key = "1234" * 16
    ids = probes.indices(key)
    assert ids.shape == (3, 1024)
    assert np.array_equal(np.sort(ids.reshape(-1)), np.arange(3072))
    assert np.array_equal(ids[0], import_module("walkthrough_inputs").sample_rows(key))
    y = np.arange(1024) % 2
    x = y[:, None].astype(float)
    score = probes.evaluate(x, y, 2, [False])
    assert score["split"] == 1
    assert score["reduction"] > 0.9
    assert score["loss"] < score["baseline"]
    # A third class appears only in the held rows. It must still incur a full loss.
    y[614:] = 2
    score = probes.evaluate(x, y, 3, [False])
    assert score["loss"] >= 1.5
    assert score["reduction"] <= 0
    with pytest.raises(ValueError, match="sample"):
        probes.evaluate(x[:-1], y, 3, [False])


def test_disjoint_recheck_does_not_change_selection(walk: ModuleType) -> None:
    import numpy as np

    probes = import_module("contrast_probes")
    key = "4567" * 16
    x = np.arange(3072, dtype=float)[:, None]
    y = x[:, 0].copy()
    before = probes.samples(x, y, 0, [False], key)
    y[probes.indices(key)[2]] = 0
    after = probes.samples(x, y, 0, [False], key)
    assert len(before) == 3
    assert before[2] != after[2]
    assert probes.aggregate(before) == probes.aggregate(after)
    with pytest.raises(ValueError, match="labeled"):
        probes.samples(x[:-1], y[:-1], 0, [False], key)
