"""Use the four disjoint 1,024-row views in each training table exactly once."""

import hashlib
import json
import sys
from importlib import import_module
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from r0.modules.episodes import CompactPredictorView, Feature

sys.path.insert(0, str(Path(__file__).parents[2] / "scripts"))
screen = import_module("mixture367.context_screen")
trainer = import_module("mixture367.tabicl_train")
schedule = trainer.mixture_schedule


def source(classes: int) -> tuple[CompactPredictorView, tuple[float | str, ...]]:
    x = np.arange(4096, dtype=float)
    values = np.column_stack((x, np.sin(x / 8)))
    vocabulary = tuple(str(i) for i in range(classes))
    y = tuple(vocabulary[i % classes] if vocabulary else float(np.cos(i)) for i in range(len(x)))
    return CompactPredictorView(
        "multiclass" if classes else "regression",
        (Feature("a", "continuous"), Feature("b", "continuous")),
        values,
        np.ones_like(values, dtype=np.uint8),
        (),
        tuple(map(str, range(len(x)))),
        3072,
        y[:3072],
        vocabulary,
        "fixture" if classes else None,
    ), y[3072:]


@pytest.mark.parametrize("classes", [0, 7])
def test_windows_never_repeat_a_row_and_only_use_the_original_split(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, classes: int
) -> None:
    base, y = source(classes)
    live = y

    def fake(pool: Path, row: dict[str, Any], queries: int) -> Any:
        return base, live[:queries]

    monkeypatch.setattr(trainer, "episode", fake)
    seen: set[int] = set()
    for window in range(4):
        live = y
        view, targets = trainer.sample(tmp_path, {"window": window}, 768, 256)
        ids = list(map(int, view.row_ids))
        assert len(ids) == len(set(ids)) == 1024
        assert not seen.intersection(ids)
        seen.update(ids)
        assert max(ids[:768]) < 3072 <= min(ids[768:])
        assert np.array_equal(base.values[ids], view.values)
        assert view.context_targets == tuple(base.context_targets[i] for i in ids[:768])
        assert targets == tuple(y[i - 3072] for i in ids[768:])
        assert view.classes == base.classes
        if classes:
            assert set(view.classes) == set(view.context_targets)
        live = tuple(reversed(y))
        other, changed = trainer.sample(tmp_path, {"window": window}, 768, 256)
        assert other.row_ids == view.row_ids
        assert other.context_targets == view.context_targets
        assert changed == tuple(live[i - 3072] for i in ids[768:])
    assert seen == set(range(4096))
    with pytest.raises(ValueError, match="window"):
        trainer.sample(tmp_path, {"window": 4}, 768, 256)
    with pytest.raises(ValueError, match="window"):
        trainer.sample(tmp_path, {"window": 1}, 512, 256)


def test_only_context_determines_if_all_four_windows_can_be_trained(tmp_path: Path) -> None:
    folder = tmp_path / "native/pool/ready"
    folder.mkdir(parents=True)
    file = folder / "test.npz"
    windows = import_module("mixture367.training_windows")
    for mode in ("good", "rare", "alias", "extreme"):
        base, y = source(3)
        values = base.values.astype(np.float64, copy=True)
        labels = list(base.context_targets)
        if mode == "rare":
            labels = ["0" if label == "2" and j > 6 else label for j, label in enumerate(labels)]
        if mode == "alias":
            ids = windows.partition(labels, base.classes)[2]
            values[ids, 0] = np.asarray(labels)[ids].astype(float)
        if mode == "extreme":
            values[328, 1] = 1e90
        meta = dict(
            episode_id="test",
            task_type=base.task_type,
            context_count=3072,
            strings=[],
            context_targets=labels,
            classes=base.classes,
            query_targets=y,
        )
        np.savez(
            file,
            metadata=np.frombuffer(json.dumps(meta).encode(), dtype=np.uint8),
            values=values,
            tags=base.tags,
        )
        row = dict(
            identity="test",
            arm="native",
            task_type=base.task_type,
            sha256=hashlib.sha256(file.read_bytes()).hexdigest(),
        )
        assert screen.inspect(tmp_path, row, 768, aliases=True) is None
        reason = screen.inspect(tmp_path, row, 768, aliases=True, windows=True)
        assert (
            reason
            == dict(
                good=None,
                rare="support_rare_class",
                alias="support_target_copy",
                extreme="support_extreme_feature",
            )[mode]
        )


def test_one_plan_has_four_distinct_windows_and_unchanged_holdouts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def pools(root: Path) -> Any:
        return {
            arm: [
                dict(
                    arm=arm,
                    identity=f"{arm}-{j}-{i}",
                    sha256=f"p{arm}-{j}-{i}",
                    source_sha256=f"s{arm}-{j}-{i}",
                    task_type="binary",
                    block=j,
                )
                for i in range(100)
                for j in (86, 94, 95)
            ]
            for arm in schedule.ARMS
        }, {}

    audited: list[str] = []

    def inspect(
        root: Path, row: dict[str, Any], context: int, *, aliases: bool, windows: bool = False
    ) -> None:
        assert aliases
        if windows:
            audited.append(row["identity"])

    monkeypatch.setattr(schedule, "read_pools", pools)
    monkeypatch.setattr(schedule, "inspect", inspect)
    base = dict(
        seed=36701,
        schedule_version=4,
        mixture="native,history",
        task="shared",
        context=768,
        queries=256,
        batch=4,
        steps=8,
        validation=16,
    )
    earlier = schedule.manifest(tmp_path, base)
    spec = dict(base, support_screen="windows-v1", steps=32)
    assert capsys.readouterr().err == ""
    plan = schedule.manifest(tmp_path, spec, progress=True)
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "stage=data screening sources=0/32" in captured.err
    assert "stage=data screened sources=32/32" in captured.err
    assert plan["support_screen"] == "windows-v1"
    assert plan["validation"] == earlier["validation"]
    assert plan["test"] == earlier["test"]
    assert len(plan["training"]) == 128
    assert len(audited) == 32
    assert len(set(audited)) == 32
    assert len({(r["source_sha256"], r["window"]) for r in plan["training"]}) == 128
    for j in range(4):
        part = plan["training"][32 * j : 32 * (j + 1)]
        assert {r["window"] for r in part} == {j}
        assert {r["identity"] for r in part} == set(audited)
        if j:
            assert [r["identity"] for r in part] != audited
    assert schedule.manifest(tmp_path, spec) == plan
    assert schedule.manifest(tmp_path, base) == earlier
    reference = import_module("mixture367.tabicl_reference")
    for r in plan["training"]:
        r["active"] = 5
    measured = reference.summarize(plan, spec)
    assert measured["distinct_training_tables"] == 32
    assert measured["queries"] == 128 * 256
    weighted = dict(spec, mixture="native=2,history,nine-wide")
    mixed = schedule.manifest(tmp_path, weighted)
    for r in mixed["training"]:
        r["active"] = 5
    assert mixed["validation"] == plan["validation"]
    assert mixed["test"] == plan["test"]
    assert reference.summarize(mixed, weighted)["tables"] == {
        "native": 64,
        "history": 32,
        "nine-wide": 32,
    }
    for wrong in ("native,history,nine-wide", "native=2,history,equal-weight"):
        with pytest.raises(ValueError, match="unmatched exposure"):
            reference.summarize(mixed, dict(spec, mixture=wrong))
    plan["training"][-1]["window"] = 2
    with pytest.raises(ValueError, match="window"):
        reference.summarize(plan, spec)
    plan["training"][-1]["window"] = 3
    plan["validation"][0]["source_sha256"] = plan["training"][0]["source_sha256"]
    with pytest.raises(ValueError, match="duplicate"):
        reference.summarize(plan, spec)
    for bad in (
        dict(steps=33),
        dict(context=512),
        dict(queries=128),
        dict(context_stage=[1, 1024]),
    ):
        with pytest.raises(ValueError, match="window"):
            schedule.manifest(tmp_path, {**spec, **bad})
