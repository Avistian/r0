"""One reproducible data plan across mixture and architecture experiments."""

import json
import sys
from collections import Counter
from importlib import import_module
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from r0.modules.episodes import CompactPredictorView, Feature
from r0.modules.model import Prediction

sys.path.insert(0, str(Path(__file__).parents[2] / "scripts"))
scheduler = import_module("mixture367.mixture_schedule")
trainer = import_module("mixture367.tabicl_train")
tasks = import_module("mixture367.context_tasks")


def pools() -> dict[str, list[dict[str, Any]]]:
    return {
        arm: [
            dict(
                identity=str(index * 100000 + block * 1000 + i),
                sha256=f"payload-{arm}-{block}-{i}",
                source_sha256=f"{arm}-{block}-{i}",
                block=block,
                arm=arm,
                task_type="regression" if i % 2 else "binary",
            )
            for block in (86, 94, 95)
            for i in range(200)
        ]
        for index, arm in enumerate(scheduler.ARMS)
    }


def config() -> dict[str, Any]:
    return dict(
        mixture="history=1,native=3",
        data_seed=10,
        profile="cpu",
        task="shared",
        seed=7,
        context=32,
        queries=8,
        lr=0.001,
        batch=4,
        steps=2,
        interval=1,
        validation=4,
    )


def test_order_independent_of_architecture_and_holdouts_independent_of_training() -> None:
    data = pools()
    spec = config()
    original = scheduler.schedule(data, spec)
    assert Counter(row["arm"] for row in original["training"]) == {"native": 6, "history": 2}
    assert [row["arm"] for row in original["validation"]] == list(scheduler.ARMS)
    assert original == scheduler.schedule(data, dict(spec, profile="paper", seed=3))
    for override in (dict(mixture="nine-wide"), dict(data_seed=111)):
        other = scheduler.schedule(data, dict(spec, **override))
        assert other["training"] != original["training"]
        assert other["validation"] == original["validation"]
        assert other["test"] == original["test"]
    for part, block in (("training", 86), ("validation", 94), ("test", 95)):
        assert {r["block"] for r in original[part]} == {block}
    for task in ("classification", "regression"):
        plan = scheduler.schedule(data, dict(spec, task=task))
        assert all(
            (r["task_type"] == "regression") == (task == "regression")
            for rows in plan.values()
            for r in rows
        )


def test_bad_publication_or_truncated_mixture_fails() -> None:
    data = pools()
    with pytest.raises(ValueError, match="too few draws"):
        scheduler.schedule(data, dict(config(), mixture="native=100,history=1"))
    for row in data["native"]:
        row["sha256"] = "repeated"
    with pytest.raises(ValueError, match="duplicate table"):
        scheduler.schedule(data, config())


def test_deduplicate_across_arms_and_splits_and_never_repeat_on_shortage() -> None:
    seen = {"reserved"}
    data = {
        "history": [dict(source_sha256="only"), dict(source_sha256="reserved")],
        "nine-wide": [dict(source_sha256="only"), dict(source_sha256="other")],
    }
    shares = scheduler.weights("history,nine-wide")
    rows = scheduler.draw(data, shares, 2, 12, seen)
    assert [r["source_sha256"] for r in rows] == ["only", "other"]
    with pytest.raises(ValueError, match="insufficient unique"):
        scheduler.draw(data, shares, 3, 12, {"reserved"})
    for invalid in ("native=0", "history,history", "revised-split", "other", "native=-1"):
        with pytest.raises(ValueError, match="distinct active arms"):
            scheduler.weights(invalid)


def test_recovery_checks_exact_draws_and_rejects_untracked_warm_starts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def sample(pool: Path, record: dict[str, str], context: int, queries: int) -> Any:
        return tasks.challenge("conditional", int(record["identity"]), context, queries)

    def read_pools(root: Path) -> Any:
        assert root == tmp_path
        return pools(), {"fixture": "v1"}

    monkeypatch.setattr(scheduler, "read_pools", read_pools)
    monkeypatch.setattr(trainer, "sample", sample)
    spec = config()
    run = tmp_path / "run"
    with pytest.raises(ValueError, match="fresh weights"):
        trainer.run(tmp_path, run, spec, initial=tmp_path / "prior.npz")
    trainer.run(tmp_path, run, spec, stop=1)
    path = run / "schedule.json"
    assert scheduler.digest(json.loads(path.read_bytes())) == scheduler.digest(
        scheduler.manifest(tmp_path, spec)
    )
    with pytest.raises(ValueError, match="changed training"):
        trainer.run(tmp_path, run, dict(spec, mixture="native"), resume=True)
    trainer.run(tmp_path, run, spec, resume=True)
    history = [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines()]
    assert history[0]["training_means"] == {}
    assert history[-1]["tables"] == 8
    assert history[-1]["query_targets"] == 64
    assert history[-1]["training_counts"] == {"cross_entropy": 4}
    assert history[-1]["training_means"]["cross_entropy"] == history[-1]["training_loss"]
    path.write_text("{}")
    with pytest.raises(ValueError, match="changed training"):
        trainer.run(tmp_path, run, spec, resume=True)


def test_permutation_breaks_row_label_pairs_only() -> None:
    validation = import_module("mixture367.mixture_validation")
    y = ("a", "b") * 16
    view = CompactPredictorView(
        "binary",
        (Feature("x", "continuous"),),
        np.arange(64, dtype=np.float32).reshape(-1, 1),
        np.ones((64, 1), dtype=np.uint8),
        (),
        tuple(map(str, range(64))),
        32,
        y,
        ("a", "b"),
        "declared",
    )
    changed = validation.shuffled(view, 11)
    assert changed.context_targets != y
    assert Counter(changed.context_targets) == Counter(y)
    assert changed.row_ids == view.row_ids
    assert np.array_equal(changed.values, view.values)
    assert np.array_equal(changed.tags, view.tags)

    def copy_labels(data: CompactPredictorView) -> Prediction:
        probs = torch.tensor([[float(t == k) for k in data.classes] for t in data.context_targets])
        return Prediction(data.query_ids, data.classes, probs, probs)

    records = [dict(arm="native", identity="x", source_sha256="b" * 64)]

    def read(record: dict[str, str]) -> tuple[CompactPredictorView, tuple[str, ...]]:
        assert record == records[0]
        return view, y

    report = validation.check_context(copy_labels, records, read)
    assert report["summary"]["binary"]["constant"] == 0.5
    assert report["summary"]["binary"]["aligned"] == 0
    assert report["summary"]["binary"]["shuffled"] > 0.5
    assert report["summary"]["binary"]["aligned_wins"] == 1


def test_extra_validation_preserves_original_exposure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def read_pools(root: Path) -> Any:
        assert root == tmp_path
        return pools(), {"fixture": "v1"}

    monkeypatch.setattr(scheduler, "read_pools", read_pools)
    spec = config()
    manifest = scheduler.manifest(tmp_path, spec)
    extra = scheduler.extra_validation(tmp_path, spec, manifest, 12)
    assert len(extra) == 12
    assert Counter(row["arm"] for row in extra) == {k: 3 for k in scheduler.ARMS}
    excluded = {
        r["source_sha256"] for key in ("training", "validation", "test") for r in manifest[key]
    }
    assert not excluded.intersection(row["source_sha256"] for row in extra)
    assert all(r["block"] == 94 for r in extra)
    with pytest.raises(ValueError, match="original schedule"):
        scheduler.extra_validation(tmp_path, spec, dict(manifest, training=[]), 12)
    with pytest.raises(ValueError, match="positive"):
        scheduler.extra_validation(tmp_path, spec, manifest, 0)
