"""More binary training problems without changing validation labels or table budgets."""

import json
import sys
from collections import Counter
from importlib import import_module
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from r0.modules.episodes import CompactPredictorView, Feature

sys.path.insert(0, str(Path(__file__).parents[2] / "scripts"))
nominal = import_module("mixture367.nominal")


def task(query: float = 0.0) -> CompactPredictorView:
    i = np.arange(128, dtype=np.float64)
    x = np.stack((i % 5, i**2, np.sin(i)), axis=1)
    x[96:] = query
    features = tuple(Feature(str(j), "continuous") for j in range(3))
    return CompactPredictorView(
        "multiclass",
        features,
        x,
        np.ones(x.shape, dtype=np.uint8),
        (),
        tuple(str(j) for j in range(len(x))),
        96,
        tuple("0123" * 24),
        tuple("01234"),
        "declared",
    )


def test_binary_tasks_keep_a_consistent_context_only_partition_across_both_policies() -> None:
    base = task()
    alternative = task(1e8)
    labels = tuple("01230124" * 4)
    changed = tuple(reversed(labels))
    settings = dict(target_policy="binary-v1")
    counts: Counter[str] = Counter()
    for pos in range(128):
        left, y = nominal.training_view(base, labels, pos, settings)
        right, z = nominal.training_view(
            alternative, changed, pos, dict(settings, observation="discrete-v1")
        )
        assert left.context_targets == right.context_targets
        assert left.classes == right.classes
        assert y == tuple(reversed(z))
        assert left.row_ids == right.row_ids == base.row_ids
        assert np.array_equal(left.values, base.values)
        assert np.array_equal(right.values[:96, 1:], base.values[:96, 1:])
        counts[left.task_type] += 1
        if left.task_type == "binary":
            assert left.classes == ("0", "1")
            assert set(left.context_targets) == set(left.classes)
            mapping = dict(zip(base.context_targets, left.context_targets, strict=True))
            assert all(
                mapping[k] == v
                for k, v in zip(base.context_targets, left.context_targets, strict=True)
            )
            assert all(k == "4" or mapping[k] == v for k, v in zip(labels, y, strict=True))
            assert set(y) <= set(left.classes)
        else:
            assert left is base
            assert y == labels
    assert 32 < counts["binary"] < 84
    assert base.task_type == "multiclass"
    with pytest.raises(ValueError, match="target"):
        nominal.training_view(base, labels, 0, dict(target_policy="anything"))


@pytest.mark.parametrize("seed", ["a", "b"])
def test_training_only_treatments_preserve_the_fixed_transformer_and_budget(seed: str) -> None:
    probe = import_module("mixture367.modal_reference")
    base = probe.spec(f"v2-2500-{seed}")
    for name, changes in (
        ("binary", {"target_policy": "binary-v1"}),
        ("categorical", {"observation": "discrete-v1"}),
        ("combined", {"target_policy": "binary-v1", "observation": "discrete-v1"}),
    ):
        settings = probe.spec(f"v2-{name}-{seed}")
        assert settings == {**base, **changes}
        audit = dict(spec=settings, schedule={"publications": {}}, schedule_sha256="hash")
        plan, _ = probe.plan_run(audit, "commit", False)
        assert plan["diagnostic_only"]
        assert float(plan["modeled_usd"]) < 2
        assert probe.exposure(settings) == probe.exposure(base)


def test_treatment_is_applied_to_training_slots_but_never_validation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    trainer = import_module("mixture367.tabicl_train")
    scheduler = import_module("mixture367.mixture_schedule")

    def inventory(root: Path) -> Any:
        return {
            arm: [
                dict(
                    arm=arm,
                    block=b,
                    identity=f"{arm}-{b}-{j}",
                    sha256=f"p-{arm}-{b}-{j}",
                    source_sha256=f"s-{arm}-{b}-{j}",
                    task_type="multiclass",
                )
                for b in (86, 94, 95)
                for j in range(100)
            ]
            for arm in scheduler.ARMS
        }, {}

    def valid(*args: object, **kwargs: object) -> None:
        return None

    def read(*args: object) -> Any:
        return task(), tuple("0123" * 8)

    monkeypatch.setattr(scheduler, "read_pools", inventory)
    monkeypatch.setattr(scheduler, "inspect", valid)
    monkeypatch.setattr(trainer, "sample", read)
    base = dict(
        mixture="native",
        task="shared",
        profile="cpu",
        seed=3,
        context=96,
        steps=4,
        queries=32,
        batch=4,
        lr=0.001,
        interval=2,
        validation=4,
        schedule_version=4,
    )
    changed = dict(base, target_policy="binary-v1", observation="discrete-v1")
    original = scheduler.manifest(tmp_path, base)
    actual = scheduler.manifest(tmp_path, changed)
    assert actual == dict(original, target_policy="binary-v1", observation="discrete-v1")
    with pytest.raises(ValueError, match="target"):
        scheduler.manifest(tmp_path, dict(changed, schedule_version=3))
    with pytest.raises(ValueError, match="target"):
        scheduler.manifest(tmp_path, dict(changed, target_policy="other"))
    trained = trainer.run(tmp_path, tmp_path / "original", base)
    modified = trainer.run(tmp_path, tmp_path / "modified", changed)

    a, b = (
        [json.loads(x) for x in (tmp_path / name / "metrics.jsonl").read_text().splitlines()]
        for name in ("original", "modified")
    )
    assert a[0] == b[0]
    assert all(r["metrics"]["multiclass"]["count"] == 4 for r in b)
    assert a[-1]["tables"] == b[-1]["tables"] == 16
    assert a[-1]["query_targets"] == b[-1]["query_targets"] == 512
    assert trainer.model.weight_fingerprint(trained) != trainer.model.weight_fingerprint(modified)
    with pytest.raises(ValueError, match="changed training"):
        trainer.run(tmp_path, tmp_path / "modified", base, resume=True)
