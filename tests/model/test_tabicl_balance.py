"""Balanced synthetic validation is independent of the training mix and the transfer checks."""

import json
import sys
from collections import Counter
from importlib import import_module
from pathlib import Path
from typing import Any

import pytest

from r0.modules.episodes import Feature, PredictorView, Row

sys.path.insert(0, str(Path(__file__).parents[2] / "scripts"))
scheduler = import_module("mixture367.mixture_schedule")
trainer = import_module("mixture367.tabicl_train")


def config() -> dict[str, Any]:
    return dict(
        mixture="native",
        profile="cpu",
        task="shared",
        seed=7,
        context=16,
        queries=4,
        lr=0.001,
        batch=2,
        steps=1,
        interval=1,
        validation=64,
        schedule_version=4,
    )


def pools() -> dict[str, list[dict[str, Any]]]:
    return {
        arm: [
            dict(
                identity=str(index * 100000 + block * 1000 + i),
                sha256=f"payload-{arm}-{block}-{i}",
                source_sha256=f"{arm}-{block}-{i}",
                block=block,
                arm=arm,
                task_type="multiclass" if (index * 100000 + block * 1000 + i) % 3 else "regression",
            )
            for block in (86, 94, 95)
            for i in range(200)
        ]
        for index, arm in enumerate(scheduler.ARMS)
    }


def count(root: Path, row: dict[str, Any]) -> int:
    assert row["block"] == 94
    return (0, 2, 5)[int(row["identity"]) % 3]


@pytest.fixture(autouse=True)
def source_fixture(monkeypatch: pytest.MonkeyPatch) -> None:
    def source(root: Path) -> Any:
        return pools(), {"fixture": "training"}

    def accept(*args: object, **kwargs: object) -> None:
        return None

    monkeypatch.setattr(scheduler, "read_pools", source)
    monkeypatch.setattr(scheduler, "inspect", accept)
    monkeypatch.setattr(scheduler, "class_count", count)


def test_balanced_checkpoint_validation_preserves_other_training_and_transfer_tables(
    tmp_path: Path,
) -> None:
    spec = config()
    old = scheduler.manifest(tmp_path, spec)
    request = dict(spec, validation_mix="balanced-v1")
    current = scheduler.manifest(tmp_path, request)
    assert {k: current[k] for k in old} == old
    balanced = current["balanced_validation"]
    assert current["validation_mix"] == "balanced-v1"
    assert len(balanced) == 96
    groups = Counter((r["arm"], count(tmp_path, r)) for r in balanced)
    assert len(groups) == 12
    assert set(groups.values()) == {8}
    assert all(r["vocabulary"] == "declared" for r in balanced if r["arm"] == "equal-weight")
    transfer = scheduler.extra_validation(tmp_path, request, current, 32, skip=704)
    assert transfer == scheduler.extra_validation(tmp_path, spec, old, 32, skip=704)
    combined = balanced + current["training"] + current["validation"] + current["test"] + transfer
    assert len({r["source_sha256"] for r in combined}) == len(combined)
    with pytest.raises(ValueError, match="overlap"):
        scheduler.extra_validation(tmp_path, request, current, 704)
    with pytest.raises(ValueError, match="balanced"):
        scheduler.manifest(tmp_path, dict(request, validation_mix="unknown"))
    with pytest.raises(ValueError, match="64 validation"):
        scheduler.manifest(tmp_path, dict(request, validation=128))


def test_step_zero_and_final_balanced_metrics_leave_weights_unchanged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def sample(root: Path, row: dict[str, Any], context: int, queries: int) -> Any:
        n = count(root, row) if row["block"] == 94 else 2
        rows = tuple(Row(str(i), (float(i % 7),)) for i in range(context + queries))
        classes = tuple(map(str, range(n)))
        y = tuple(classes[i % n] if n else float(i % 5) for i in range(len(rows)))
        view = PredictorView(
            "regression" if not n else "binary" if n == 2 else "multiclass",
            (Feature("x", "continuous"),),
            rows[:context],
            y[:context],
            rows[context:],
            classes,
            "fixture" if n else None,
        )
        return view, y[context:]

    monkeypatch.setattr(trainer, "sample", sample)
    spec = config()
    before = trainer.run(tmp_path, tmp_path / "original", spec)
    path = tmp_path / "balanced"
    after = trainer.run(tmp_path, path, dict(spec, validation_mix="balanced-v1"))
    assert trainer.model.weight_fingerprint(before) == trainer.model.weight_fingerprint(after)
    events = list(map(json.loads, (path / "metrics.jsonl").read_text().splitlines()))
    assert [r["step"] for r in events] == [0, 1]
    for event in events:
        report = event["balanced_validation"]
        assert report["tables"] == 96
        assert set(report["source"]) == set(scheduler.ARMS)
        assert set(report["task"]) == {"binary", "multiclass", "regression"}
        assert -1 <= report["macro"] <= 1
        assert report["macro"] == pytest.approx(sum(report["source"].values()) / 4)
        assert report["macro"] == pytest.approx(sum(report["task"].values()) / 3)
        assert sum(g["count"] for g in event["metrics"].values()) == 64
