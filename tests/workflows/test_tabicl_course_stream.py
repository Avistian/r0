"""Local verification for course_stream."""

import sys
from importlib import import_module
from pathlib import Path
from types import ModuleType

import pytest


@pytest.fixture
def study(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    root = Path(__file__).parents[2]
    paths = [
        "docs/verification/issue367/tabicl",
        "scripts/mixture366",
        "scripts/mixture367",
        "scripts",
    ]
    monkeypatch.setattr(sys, "path", [*(str(root / p) for p in paths), *sys.path])
    return import_module("course_stream")


def _rows() -> list[dict[str, object]]:
    from hashlib import sha256

    rows: list[dict[str, object]] = []
    for i in range(4):
        keys = {
            k: sha256(f"{k}-{i}".encode()).hexdigest()
            for k in ("identity", "source_sha256", "sha256")
        }
        rows.append(dict(keys, task_type="binary", slot=i, class_order=[1, 0]))
    return [dict(row, window=w) for w in range(4) for row in rows[w:] + rows[:w]]


def test_training_addresses_round_trip_with_different_pass_orders(study: ModuleType) -> None:
    data = _rows()
    result = study.compact(data)
    assert len(result["tables"]) == 4
    assert result["order"][1] == [1, 2, 3, 0]
    assert all("window" not in row for row in result["tables"])
    assert study.restore(result) == data
    assert study.batch(data, 4) == data[-4:]
    for step in (0, -1, 5, True):
        with pytest.raises(ValueError, match="update"):
            study.batch(data, step)


@pytest.mark.parametrize("key", ["identity", "source_sha256", "sha256", "class_order", "window"])
def test_one_changed_training_record_stops_export(study: ModuleType, key: str) -> None:
    data = _rows()
    data[8][key] = [0, 1] if key == "class_order" else 0
    with pytest.raises(ValueError, match="training"):
        study.compact(data)


def test_require_distinct_sources_and_four_complete_passes(study: ModuleType) -> None:
    data = _rows()
    result = study.compact(data)
    result["order"][2] = [0, 0, 1, 2]
    with pytest.raises(ValueError, match="permutation"):
        study.restore(result)
    result = study.compact(data)
    result["order"][1][1] = True
    with pytest.raises(ValueError, match="permutation"):
        study.restore(result)
    for row in data:
        if row["slot"] == 2:
            row["source_sha256"] = data[0]["source_sha256"]
    with pytest.raises(ValueError, match="distinct"):
        study.compact(data)
    with pytest.raises(ValueError, match="training"):
        study.compact(_rows()[:-1])


def test_synthetic_validation_and_test_never_enter_training_export(study: ModuleType) -> None:
    plan = dict(training=_rows(), balanced_validation=[dict(identity="held")])
    actual = study.digest(plan)
    report = study.extract(plan, actual)
    assert "held" not in str(report)
    assert study.restore(report) == plan["training"]
    plan["balanced_validation"] = []
    with pytest.raises(ValueError, match="schedule digest"):
        study.extract(plan, actual)


def test_training_reader_checks_digest_size_order_and_tasks(study: ModuleType) -> None:
    import hashlib
    import json

    rows: list[dict[str, str]] = []
    for i in range(10_000):
        label = ("binary", "multiclass", "regression")[i % 3]
        row = {str(k): f"{i:064x}" for k in study.KEYS}
        rows.append(dict(row, task_type=label))
    obj = {
        "tables": rows,
        "order": [list(range(10_000))] * 4,
        "effective": [r["task_type"] for r in rows],
    }
    restored = study.restore(obj)
    order = json.dumps([r["identity"] for r in restored]).encode()
    receipt = dict(
        record_sha256=study.digest(obj),
        training_sha256=study.digest(restored),
        training_order=hashlib.sha256(order).hexdigest(),
        views={"binary": 13336, "multiclass": 13332, "regression": 13332},
    )
    assert study.check(obj, receipt) == restored
    problems = ["address digest", "training sequence", "different order", "task composition"]
    for field, message in zip(receipt, problems, strict=True):
        with pytest.raises(ValueError, match=message):
            study.check(obj, dict(receipt, **{field: None}))


def test_only_two_observed_classes_can_explain_a_changed_source_task(study: ModuleType) -> None:
    data = _rows()
    data[0]["task_type"] = "multiclass"
    data[1]["task_type"] = "regression"
    actual = ["binary", "regression", "binary", "binary"]
    assert study.exposure(data[:4], actual) == {"binary": 12, "regression": 4}
    for unknown in (actual[:-1], ["binary"] * 4, ["binary", "regression", "multiclass", "binary"]):
        with pytest.raises(ValueError, match="effective"):
            study.exposure(data[:4], unknown)
