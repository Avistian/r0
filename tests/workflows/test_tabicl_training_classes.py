"""The typed input schedule randomizes class indices without reassigning labels to rows."""

import sys
from importlib import import_module
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from r0.modules.episodes import CompactPredictorView, Feature
from r0.modules.model.lib.preprocessing import pack_targets


@pytest.fixture
def train(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    root = Path(__file__).parents[2]
    paths = ["docs/verification/issue367/tabicl", "scripts/mixture367", "scripts"]
    monkeypatch.setattr(sys, "path", [*(str(root / p) for p in paths), *sys.path])
    return import_module("mixture367.tabicl_train")


def physical(k: int) -> tuple[CompactPredictorView, tuple[str, ...]]:
    classes = tuple(map(str, range(k)))
    targets = tuple(str(i % k) for i in range(4096))
    view = CompactPredictorView(
        "binary" if k == 2 else "multiclass",
        (Feature("n", "continuous"),),
        np.arange(4096, dtype=np.float32)[:, None],
        np.ones((4096, 1), dtype=np.uint8),
        (),
        tuple(map(str, range(4096))),
        3072,
        targets[:3072],
        classes,
        "declared",
    )
    return view, targets[3072:]


@pytest.mark.parametrize(
    ("slot", "order"), [(768, [1, 0]), (769, [1, 2, 0]), (775, [3, 4, 0, 1, 2])]
)
def test_the_same_label_index_reaches_context_and_cross_entropy_across_windows(
    train: ModuleType, slot: int, order: list[int], monkeypatch: pytest.MonkeyPatch
) -> None:
    windows = import_module("mixture367.training_windows")
    tasks = import_module("mixture367.tabicl_specialists")
    schedule = import_module("mixture367.typed_schedule")
    assert schedule.class_order(slot) == order
    x, y = physical(len(order))
    monkeypatch.setattr(train, "episode", Mock(return_value=(x, y)))
    row = dict(slot=slot, vocabulary="declared", task_type=x.task_type)
    ordinary, truth = train.sample(Path(), row, 3072, 1024)
    assert ordinary is x
    assert truth == y
    record = dict(row, class_order=order)
    full, targets = train.sample(Path(), record, 3072, 1024)
    assert full.classes == tuple(x.classes[j] for j in order)
    assert targets == y
    verify = import_module("label_order")
    receipt = verify.verify_labels(x, y, full, targets, slot)
    assert receipt["context"] == 3072
    assert receipt["queries"] == 1024
    assert receipt["moved"] == 1
    with pytest.raises(ValueError, match="assignment"):
        verify.verify_labels(x, y, x, y, slot)
    with pytest.raises(ValueError, match="assignment"):
        verify.verify_labels(x, y, full, targets[::-1], slot)
    for number, (before, labels) in enumerate(windows.views(x, y, range(4))):
        part, selected = train.sample(Path(), dict(record, window=number), 768, 256)
        assert selected == labels
        assert part.context_targets == before.context_targets
        assert part.row_ids == before.row_ids
        assert part.features == before.features
        assert part.classes == full.classes
        assert np.array_equal(part.values, before.values)
        assert np.array_equal(part.tags, before.tags)
        encoded = pack_targets(part, torch.device("cpu"))[0]
        inverse = np.argsort(order)
        np.testing.assert_array_equal(
            encoded.numpy(), inverse[np.array(before.context_targets, dtype=int)]
        )
        # Set the unique winning output to the independently mapped answer.
        logits = torch.full((256, 10), -20.0)
        logits[torch.arange(256), inverse[np.array(labels, dtype=int)]] = 20
        pred = SimpleNamespace(query_ids=part.query_ids, classes=part.classes, raw=logits)
        assert float(tasks.v2_loss(pred, selected)) < 1e-6
        pred.classes = before.classes
        assert float(tasks.v2_loss(pred, selected)) > 1
    assert x.classes == tuple(map(str, range(len(order))))


def test_changed_or_unexpected_class_orders_fail_before_loading_outputs(
    train: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    x, y = physical(3)
    monkeypatch.setattr(train, "episode", Mock(return_value=(x, y)))
    row = dict(slot=769, task_type=x.task_type, vocabulary="declared", class_order=[1, 2, 0])
    for change in (
        {"class_order": [2, 1, 0]},
        {"class_order": [1, 2, False]},
        {"class_order": [1, 1, 0]},
        {"class_order": None},
        {"class_order": [1, 0]},
        {"slot": 768},
        {"slot": -1},
        {"slot": True},
        {"task_type": "binary"},
        {"vocabulary": "active"},
        {"arm": "native"},
    ):
        with pytest.raises(ValueError, match="class order"):
            train.sample(Path(), {**row, **change}, 3072, 1024)


def test_presentation_is_only_for_assigned_classification_slots(train: ModuleType) -> None:
    schedule = import_module("mixture367.typed_schedule")
    assigned = set(schedule.addresses())
    for slot in range(10752, 10800):
        if slot not in assigned or slot % 3 == 2:
            with pytest.raises(ValueError, match="class order"):
                schedule.class_order(slot)
        else:
            order = schedule.class_order(slot)
            assert sorted(order) == list(range(schedule.class_count(slot)))
