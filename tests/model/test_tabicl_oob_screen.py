"""An out-of-bag training screen must ignore held-out blocks and query labels."""

import hashlib
import json
import sys
from importlib import import_module
from pathlib import Path
from typing import Any

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parents[2] / "scripts"))


def example(root: Path, task: str, *, signal: bool, query: int) -> dict[str, Any]:
    folder = root / "native/pool/ready"
    folder.mkdir(parents=True, exist_ok=True)
    identity = "a" * 64
    path = folder / f"{identity}.npz"
    x = np.arange(4096, dtype=float)[:, None] % 64
    y = (x[:3072, 0] > 31).astype(int).tolist()
    if not signal:
        x[:] = 0
    x[3072:] = query
    labels = task == "binary"
    meta = dict(
        episode_id=identity,
        task_type=task,
        context_count=3072,
        context_targets=[str(t) for t in y] if labels else y,
        query_targets=[str(query) if labels else query] * 1024,
        classes=["0", "1"] if labels else [],
        strings=[],
    )
    np.savez(
        path,
        metadata=np.frombuffer(json.dumps(meta).encode(), dtype=np.uint8),
        values=x,
        tags=np.ones_like(x),
    )
    return dict(
        block=86,
        arm="native",
        identity=identity,
        task_type=task,
        active=1,
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
    )


@pytest.mark.parametrize("task", ["binary", "regression"])
def test_only_signal_in_training_context_can_qualify_a_table(tmp_path: Path, task: str) -> None:
    screen = import_module("mixture367.tabicl_filter")
    for signal in (True, False):
        before = screen.assess(tmp_path, example(tmp_path, task, signal=signal, query=0))
        after = screen.assess(tmp_path, example(tmp_path, task, signal=signal, query=1))
        assert before == after
        # A few resamples can favor the noisy out-of-bag estimate even for a
        # constant input. Only the signal fixture must win on every resample.
        if signal:
            assert before["wins"] == 200
        else:
            assert 0 <= before["wins"] < 190
        assert before["accepted"] is signal
    for block in (94, 95):
        with pytest.raises(ValueError, match="training block"):
            screen.assess(tmp_path, {"block": block})


def test_context_screen_preserves_extreme_finite_features_before_the_tree_cast() -> None:
    screen = import_module("mixture367.tabicl_filter")
    values = np.tile([[-1e120, -1e-120], [1e120, 1e-120]], (1536, 1))
    labels = {"classes": [], "context_targets": [-1e200, 1e200] * 1536}
    with np.errstate(over="raise"):
        x, y = screen.inputs(values, np.ones_like(values), labels)
        assert np.isfinite(np.square(y)).all()
    assert np.isfinite(x).all()
    assert np.all(x[1] > x[0])
    assert screen.bootstrap_wins(x, y) == 200


def test_oob_support_preserves_late_classes_and_rejects_short_contexts() -> None:
    screen = import_module("mixture367.tabicl_filter")
    values = np.arange(1024, dtype=float)[:, None]
    tags = np.ones_like(values)
    labels = ["a"] * 1023 + ["b"]
    meta = {"classes": ["a", "b", "c"], "context_targets": labels}
    x, y = screen.inputs(values, tags, meta)
    assert x.shape == (768, 1)
    assert x[-2, 0] == pytest.approx(766 / 1023)
    assert x[-1, 0] == 1
    np.testing.assert_array_equal(y.sum(0), [767, 1])
    with pytest.raises(ValueError, match="invalid training support"):
        screen.inputs(values, tags, dict(meta, context_targets=labels[:767]))
