"""One optimizer update still weights each table equally within its own task."""

import json
import sys
from importlib import import_module
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from r0.modules import model
from r0.modules.episodes import CompactPredictorView, Feature

sys.path.insert(0, str(Path(__file__).parents[2] / "scripts"))
train = import_module("mixture367.tabicl_train")


def synthetic(
    row: dict[str, Any], context: int, queries: int
) -> tuple[CompactPredictorView, tuple[float | str, ...]]:
    i = int(row["identity"])
    width = row["active"]
    count = context + queries
    x = np.random.default_rng(i).standard_normal((count, width))
    x[:, 0] = np.arange(count) % 4
    regression = row["task_type"] == "regression"
    y = tuple(float(v) if regression else str(int(v > 0) + int(v > 1)) for v in x[:, -1])
    return CompactPredictorView(
        row["task_type"],
        tuple(Feature(str(j), "continuous") for j in range(width)),
        x,
        np.ones(x.shape, dtype=np.uint8),
        (),
        tuple(map(str, range(count))),
        context,
        y[:context],
        () if regression else ("0", "1", "2"),
        None if regression else "declared",
    ), y[context:]


@pytest.fixture
def spec(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    rows = [
        dict(
            arm="native",
            identity=str(i),
            active=w,
            task_type="regression" if i % 3 == 0 else "multiclass",
        )
        for i, w in enumerate((5, 4, 6, 8, 3, 11, 5, 3, 4, 3, 7, 7, 2, 4, 3, 5))
    ]

    def schedule(pool: Path, settings: dict[str, Any], *, progress: bool = False) -> Any:
        return dict(training=rows[:12], validation=rows[12:], test=[], publications={})

    def read(pool: Path, row: dict[str, Any], context: int, queries: int) -> Any:
        return synthetic(row, context, queries)

    monkeypatch.setattr(train.mixture_schedule, "manifest", schedule)
    monkeypatch.setattr(train, "sample", read)
    return dict(
        mixture="native",
        profile="cpu",
        task="shared",
        seed=36701,
        context=24,
        queries=5,
        batch=6,
        steps=2,
        validation=4,
        interval=1,
        lr=0.0008,
        init="default",
        optimizer="muon-v2-fp32",
        lr_schedule="cosine",
        v2_layout=True,
        loss_recipe="v2",
        separate_tasks=True,
        precision="fp32",
        checkpoint_activations=True,
        checkpoint_above=10,
        observation="discrete-v1",
    )


def test_groups_respect_task_width_limit_and_original_per_task_divisor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, spec: dict[str, Any]
) -> None:
    seen: list[tuple[int, ...]] = []
    forward = model.TabICLv2.forward_tables

    def trace(
        self: model.TabICLv2, views: list[CompactPredictorView]
    ) -> tuple[model.Prediction, ...]:
        seen.append(tuple(len(v.features) for v in views))
        return forward(self, views)

    baseline = tmp_path / "baseline"
    train.run(tmp_path, baseline, spec)
    assert not seen
    monkeypatch.setattr(model.TabICLv2, "forward_tables", trace)
    batched = tmp_path / "batched"
    train.run(tmp_path, batched, dict(spec, table_batch_columns=10))
    assert (4, 6) in seen
    assert (11,) in seen
    assert sum(map(len, seen)) == 12
    assert all(sum(widths) <= 10 or len(widths) == 1 for widths in seen)
    original, accelerated = (
        list(map(json.loads, (p / "metrics.jsonl").read_text().splitlines()))
        for p in (baseline, batched)
    )
    assert original[0] == accelerated[0]
    assert original[1]["training_counts"] == accelerated[1]["training_counts"]
    assert original[1]["training_means"] == pytest.approx(
        accelerated[1]["training_means"], abs=1e-6
    )


@pytest.mark.parametrize("precision", ["fp32", "bf16"])
@pytest.mark.parametrize("batched", [False, True])
def test_split_restore_and_binary_treatment_preserve_independent_regressor(
    tmp_path: Path, spec: dict[str, Any], precision: str, batched: bool
) -> None:
    setting = dict(spec, precision=precision)
    if batched:
        setting.update(table_batch_columns=64)
    full = train.run(tmp_path, tmp_path / "full", setting)
    train.run(tmp_path, tmp_path / "checkpoint", setting, stop=1)
    restored = train.run(tmp_path, tmp_path / "checkpoint", setting, resume=True)
    for k, v in full.state_dict().items():
        assert torch.equal(v, restored.state_dict()[k])
    alternate = train.run(tmp_path, tmp_path / "binary", dict(setting, target_policy="binary-v1"))
    assert model.weight_fingerprint(full.regression) == model.weight_fingerprint(
        alternate.regression
    )
    assert model.weight_fingerprint(full.classification) != model.weight_fingerprint(
        alternate.classification
    )


@pytest.mark.parametrize("value", [0, -4, True, 2.5])
def test_invalid_batch_columns_fail_before_reading_data(
    tmp_path: Path, spec: dict[str, Any], value: object
) -> None:
    with pytest.raises(ValueError, match="batch"):
        train.run(tmp_path, tmp_path / "run", dict(spec, table_batch_columns=value))
    with pytest.raises(ValueError, match="batch"):
        train.run(
            tmp_path,
            tmp_path / "legacy",
            dict({k: v for k, v in spec.items() if k != "loss_recipe"}, table_batch_columns=16),
        )
