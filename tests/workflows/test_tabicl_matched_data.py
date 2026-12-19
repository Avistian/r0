"""Preserve synthetic identities, row values and targets through the new observation policy."""

import hashlib
import io
import json
import sys
from importlib import import_module
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest


@pytest.fixture
def prepare(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    root = Path(__file__).parents[2]
    paths = [
        "docs/verification/issue367/tabicl",
        "scripts/mixture366",
        "scripts/mixture367",
        "scripts",
    ]
    monkeypatch.setattr(sys, "path", [*(str(root / p) for p in paths), *sys.path])
    return import_module("matched_table")


def data(
    *, new_value: float = 99.0, unknown: bool = False, constant: bool = False
) -> tuple[bytes, dict[str, object]]:
    rng = np.random.default_rng(42)
    values = rng.normal(size=(4096, 4)).astype(np.float32)
    values[:, 0] = rng.choice([-0.43, 0.63, 1.83], size=len(values))
    values[-1, 0] = new_value
    if constant:
        values[:3072, 1] = 4
        values[3072:, 1] = new_value
    tags = np.ones_like(values, dtype=np.uint8)
    values[2, 0], tags[2, 0] = 0, 0
    metadata = dict(
        version="compact-episode-fp32-v1",
        source_task_id="task",
        episode_id="a" * 64,
        task_type="multiclass",
        class_provenance="capacity",
        features=[
            dict(name=f"x{i}", kind="continuous", unit=None, timezone=None, order=[])
            for i in range(4)
        ],
        row_ids=list(map(str, range(len(values)))),
        context_count=3072,
        context_targets=["1", "3"] * 1536,
        query_targets=["1", "2" if unknown else "3"] * 512,
        classes=["0", "1", "2", "3"],
        strings=[],
    )
    out = io.BytesIO()
    encoded = np.frombuffer(json.dumps(metadata).encode(), dtype=np.uint8)
    np.savez(out, values=values, tags=tags, metadata=encoded)
    raw = out.getvalue()
    return raw, dict(
        identity="a" * 64,
        source_sha256="b" * 64,
        sha256=hashlib.sha256(raw).hexdigest(),
        task_type="multiclass",
        active=4,
        arm="native",
        effective="binary",
    )


def test_nominal_recovery_preserves_numeric_values_and_query_blind_vocabulary(
    prepare: ModuleType,
) -> None:
    raw, row = data()
    result = prepare.transform(raw, row, "CNNN")
    orig = prepare.decode(raw)
    actual = prepare.decode(result)
    assert actual.episode_id != orig.episode_id
    assert actual.view.classes == ("1", "3")
    assert actual.view.task_type == "binary"
    assert actual.view.features[0].kind == "categorical"
    assert actual.view.features[1:] == orig.view.features[1:]
    assert actual.view.context_targets == orig.view.context_targets
    assert actual.query_targets == orig.query_targets
    assert actual.view.row_ids == orig.view.row_ids
    assert actual.view.tags[2, 0] == 0
    assert np.array_equal(prepare.decoded_x(actual), prepare.decoded_x(orig), equal_nan=True)
    other = prepare.decode(prepare.transform(*data(new_value=-77.0), "CNNN"))
    assert np.array_equal(other.view.values[:3072], actual.view.values[:3072])
    assert other.view.strings[:-1] == actual.view.strings[:-1]
    assert other.view.strings[-1] != actual.view.strings[-1]
    assert prepare.transform(raw, row, "CNNN") == result


def test_constant_removal_uses_only_labeled_rows_and_preserves_every_other_value(
    prepare: ModuleType,
) -> None:
    trim = import_module("matched_trim")
    for level in (4.0, -89.0):
        raw = prepare.transform(*data(constant=True, new_value=level), "CCNN")
        before = prepare.decode(raw)
        assert prepare.reason(before) == "constant"
        result, indices = trim.drop(raw)
        assert indices == [0, 2, 3]
        after = prepare.decode(result)
        assert prepare.reason(after) is None
        assert after.episode_id != before.episode_id
        assert after.view.features == tuple(before.view.features[i] for i in indices)
        assert after.view.context_targets == before.view.context_targets
        assert after.query_targets == before.query_targets
        assert np.array_equal(after.view.values, before.view.values[:, indices])
        assert np.array_equal(after.view.tags, before.view.tags[:, indices])
    with pytest.raises(ValueError, match="constant"):
        trim.drop(prepare.transform(*data(), "CNNN"))


def test_bad_provenance_and_unseen_query_response_fail(prepare: ModuleType) -> None:
    raw, row = data()
    with pytest.raises(ValueError, match="digest"):
        prepare.transform(raw + b"bad", row, "CNNN")
    for mask in ("C", "CN?N", None):
        with pytest.raises(ValueError, match="origin"):
            prepare.transform(raw, row, mask)
    with pytest.raises(ValueError, match="class|vocabulary|target"):
        prepare.transform(*data(unknown=True), "CNNN")


def test_hidden_values_cannot_create_new_levels_or_new_labels(prepare: ModuleType) -> None:
    raw, row = data()
    a = prepare.decode(prepare.transform(raw, row, "CNNN", corruption=("random", 0.1, 42)))
    b = prepare.decode(raw)
    forward = prepare.decoded_x(a)
    original = prepare.decoded_x(b)
    observed = np.isfinite(forward)
    assert np.array_equal(forward[observed], original[observed])
    assert np.isnan(forward).sum() > 200
    assert np.isnan(forward[2, 0])
    assert np.isnan(forward[:, 0]).any()
    assert a.query_targets == b.query_targets
    assert a.view.context_targets == b.view.context_targets
