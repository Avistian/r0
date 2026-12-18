"""An independently addressed graph draw fixes types and target size before labels exist."""

import hashlib
import sys
from collections import Counter
from importlib import import_module
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest

from r0.modules import delivery


@pytest.fixture
def pilot(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    root = Path(__file__).parents[2]
    paths = ["docs/verification/issue367/tabicl", "scripts/mixture367", "scripts"]
    monkeypatch.setattr(sys, "path", [*(str(root / p) for p in paths), *sys.path])
    return import_module("typed_graph")


def test_requested_tasks_and_feature_regimes_are_crossed(pilot: ModuleType) -> None:
    plan = [pilot.proposal(i, 0) for i in range(384)]
    assert len({r.seed for r in plan}) == 384
    assert {r.seed for r in plan}.isdisjoint({pilot.proposal(i, 1).seed for i in range(384)})
    assert plan == [pilot.proposal(i, 0) for i in range(384)]
    assert Counter(r.classes for r in plan) == {0: 128, 2: 128, **dict.fromkeys(range(3, 11), 16)}
    cells = Counter((r.task, r.width, r.quarters) for r in plan)
    assert len(cells) == 48
    assert set(cells.values()) == {8}
    assert {r.width for r in plan} == {8, 16, 32, 64}
    for r in plan:
        assert len(r.levels) == r.width
        assert sum(k > 1 for k in r.levels) * 4 == r.width * r.quarters
        if r.quarters == 3:
            assert max(r.levels) > 32
        assert pilot.proposal(r.slot, 1).classes == r.classes
    for invalid in (-1, 0.5, True):
        with pytest.raises(ValueError, match="address"):
            pilot.proposal(invalid, 0)
        with pytest.raises(ValueError, match="address"):
            pilot.proposal(0, invalid)


def test_graph_observation_preserves_codes_and_never_uses_query_for_selection(
    pilot: ModuleType,
) -> None:
    req = next(
        r
        for r in (pilot.proposal(i, 0) for i in range(48))
        if r.classes == 2 and r.quarters == 2 and r.width == 8
    )
    rng = np.random.default_rng(42)
    x = np.stack(
        [rng.integers(k, size=4096) if k else rng.normal(size=4096) for k in req.levels], axis=1
    ).astype(np.float32)
    y = rng.integers(2, size=4096)
    assert pilot.reason(req, x, y) is None
    changed = y.copy()
    changed[3072:] = 0
    xx = x.copy()
    xx[3072:] = 0
    assert pilot.reason(req, xx, changed) is None
    col = next(i for i, k in enumerate(req.levels) if k)
    bad = x.copy()
    bad[0, col] = req.levels[col]
    with pytest.raises(ValueError, match="categorical"):
        pilot.reason(req, bad, y)
    bad[0, col] = 0.5
    with pytest.raises(ValueError, match="categorical"):
        pilot.reason(req, bad, y)
    copied = x.copy()
    copied[:, col] = y
    assert pilot.reason(req, copied, y) is not None
    sparse = y.copy()
    sparse[:3072] = 0
    sparse[:3] = 1
    assert pilot.reason(req, x, sparse) is not None
    assert pilot.reason(req, x, np.zeros(4096, dtype=np.int64)) is not None
    constant = x.copy()
    constant[:3072, col] = 0
    assert pilot.reason(req, constant, y) is not None
    active, kept = pilot.active(req, constant)
    assert active.levels == req.levels[:col] + req.levels[col + 1 :]
    assert kept == [i for i in range(8) if i != col]
    assert active.width == 7
    assert pilot.reason(active, constant[:, kept], y) is None
    constant[3072:] = 0
    assert pilot.active(req, constant) == (active, kept)
    numeric = constant.copy()
    numeric[:, [i for i, k in enumerate(req.levels) if k]] = 0
    reduced, _ = pilot.active(req, numeric)
    assert not any(reduced.levels)
    assert pilot.reason(reduced, numeric[:, np.asarray(req.levels) == 0], y) == "no_categories"


def test_nonfinite_graph_is_recorded_and_never_used_for_training(
    pilot: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    req = pilot.proposal(23, 0)
    x = np.zeros((4096, req.width), dtype=np.float32)
    y = np.zeros(4096, dtype=np.float32)
    x[:3072, 0] = np.inf
    y[-1] = np.nan

    def example(_: object):
        return x, y

    monkeypatch.setattr(pilot, "generate", example)
    result, episode = pilot.sample(req)
    assert episode is None
    assert result["reason"] == "nonfinite_graph"
    assert result["invalid_cells"] == 3072
    assert result["invalid_targets"] == 1
    assert "sha256" not in result


def test_training_loader_reads_graph_types_and_rejects_relabeling_or_corruption(
    pilot: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    audit = import_module("audit_typed_graph")
    req = pilot.proposal(9, 0)
    rng = np.random.default_rng(42)
    x = np.stack(
        [rng.integers(k, size=4096) if k else rng.normal(size=4096) for k in req.levels],
        axis=1,
    ).astype(np.float32)
    numeric = [i for i, size in enumerate(req.levels) if not size]
    x[:, numeric[0]] = 0
    y = (x[:, numeric[1]] + rng.normal(size=4096) * 0.4 > 0).astype(np.int64)

    def example(_: object):
        return x, y

    monkeypatch.setattr(pilot, "generate", example)
    row, episode = pilot.sample(req)
    assert row["reason"] == "accepted"
    assert row["active"] == 7
    ready = tmp_path / "ready"
    ready.mkdir()
    path = ready / (row["identity"] + ".npz")
    delivery.write_episode(
        path, episode, available_bytes=16 << 20, version="compact-episode-fp32-v1"
    )
    row.update(
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        vocabulary="declared",
        task_type=episode.task_type,
    )
    evidence = audit.check_episode(tmp_path, row, req)
    assert evidence["categorical_features"] == 6
    assert evidence["above_32"] == 1
    assert evidence["query_targets"] == 1024
    assert evidence["binary_views"] == 4
    learner = import_module("learn_typed_graph")
    for window in range(4):
        record = dict(row, window=window)
        typed, targets = learner.example(tmp_path, record, "typed")
        coded, original_targets = learner.example(tmp_path, record, "codes")
        assert targets == original_targets
        assert typed.row_ids == coded.row_ids
        assert typed.context_targets == coded.context_targets
        assert len(typed.features) == len(coded.features)
        assert all(feature.kind == "continuous" for feature in coded.features)
        assert sum(feature.kind == "categorical" for feature in typed.features) == 6
        assert np.all(coded.tags == 1)
        indices = [int(i[1:]) for i in typed.row_ids]
        assert np.array_equal(coded.values, x[indices][:, row["kept"]])
        assert targets == tuple(str(label) for label in y[indices[768:]])
    for bad in (
        dict(vocabulary="active"),
        dict(levels=[0] * 7),
        dict(kept=list(range(7))),
        dict(source_sha256="a" * 64),
    ):
        with pytest.raises(ValueError, match="training metadata|observation"):
            audit.check_episode(tmp_path, {**row, **bad}, req)
    path.write_bytes(b"corrupted")
    with pytest.raises(ValueError, match="changed synthetic"):
        audit.check_episode(tmp_path, row, req)


@pytest.mark.parametrize("classification", [True, False])
def test_context_permutation_detects_category_signal_and_keeps_joint_rows(
    pilot: ModuleType, classification: bool
) -> None:
    signal = import_module("graph_signal")
    rng = np.random.default_rng(42)
    codes = rng.integers(8, size=3072)
    x = np.column_stack((codes, 2 * codes, rng.normal(size=len(codes))))
    original = x.copy()
    mask = np.array([True, True, False])
    changed = signal.shuffle(x, mask, np.random.default_rng(4))
    assert np.array_equal(changed[:, 1], 2 * changed[:, 0])
    assert np.array_equal(changed[:, 2], x[:, 2])
    assert not np.array_equal(changed[:, 0], x[:, 0])
    assert np.array_equal(original, x)
    classes = 2 if classification else 0
    labels = codes % 2 if classification else np.square(codes)
    values = signal.measure(x, labels, classes, mask, 212)
    assert values["score"] > 0.9
    assert values["drop_categories"] > 0.75
    assert abs(values["drop_numbers"]) < 0.01
    assert values["drop_above_32"] == 0
    assert signal.measure(x, labels, classes, mask, 212) == values
    with pytest.raises(ValueError, match="context"):
        signal.measure(x[:-1], labels[:-1], classes, mask, 212)


def test_fresh_comparison_requires_matching_training_examples_and_initialization(
    pilot: ModuleType,
) -> None:
    check = import_module("typed_graph_study")
    initial = {"step": 0, "weights": "a" * 64, "macro": 0.0, "task": {"binary": -0.1}}
    middle = dict(initial, step=192, weights="b" * 64)
    last = dict(initial, step=384, weights="c" * 64, macro=0.1)
    left = dict(seed=36701, order="fixed", history=[initial, middle, last])
    right = dict(
        left,
        history=[
            initial,
            dict(middle, weights="d" * 64),
            dict(last, weights="e" * 64, macro=0.15, task={"binary": 0.05}),
        ],
    )
    diff = check.compare({"typed": right, "codes": left})
    assert diff["macro"] == pytest.approx(0.05)
    assert diff["task"]["binary"] == pytest.approx(0.15)
    for bad in (
        dict(left, seed=36702),
        dict(left, order="changed"),
        dict(left, history=[dict(initial, weights="f" * 64), middle, last]),
        dict(left, history=[initial, middle, dict(last, step=383)]),
        right,
    ):
        with pytest.raises(ValueError, match="paired"):
            check.compare({"typed": right, "codes": bad})
