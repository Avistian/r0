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
from r0.modules.model import pack_targets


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


@pytest.mark.parametrize("number", range(4))
def test_larger_support_keeps_the_same_queries_class_mapping_and_order(
    train: ModuleType, number: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    view, truth = physical(3)
    monkeypatch.setattr(train, "episode", Mock(return_value=(view, truth)))
    row = dict(slot=769, task_type=view.task_type, vocabulary="declared", class_order=[1, 2, 0])
    short = [train.sample(Path(), dict(row, window=j), 768, 256)[0] for j in range(4)]
    for count in (1, 2, 4):
        record = dict(row, window=number, context_windows=count)
        actual, labels = train.sample(Path(), record, count * 768, 256)
        assert actual.classes == ("1", "2", "0")
        assert actual.query_ids == view.query_ids[number::4]
        assert labels == truth[number::4]
        expected = sorted(
            int(row_id) for i in range(count) for row_id in short[(number + i) % 4].row_ids[:768]
        )
        assert actual.row_ids[: count * 768] == tuple(map(str, expected))
        assert actual.context_targets == tuple(view.context_targets[j] for j in expected)
        assert not set(actual.row_ids[: count * 768]).intersection(view.query_ids)
        indexed = list(map(int, actual.row_ids))
        np.testing.assert_array_equal(actual.values, view.values[indexed])
        np.testing.assert_array_equal(actual.tags, view.tags[indexed])
        with pytest.raises(ValueError, match="window"):
            train.sample(Path(), record, count * 768 + 1, 256)
    for invalid in (False, True, 0, 3, 5, 1.0, "4", None):
        with pytest.raises(ValueError, match="window"):
            train.sample(Path(), dict(row, window=number, context_windows=invalid), 768, 256)
