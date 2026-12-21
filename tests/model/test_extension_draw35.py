"""Check the continuation schedule and row accounting independently of paid jobs."""

import sys
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

pytestmark = pytest.mark.usefixtures("architecture35_scripts")
ROOT = Path(__file__).parents[2] / "docs" / "verification" / "issue35"


@pytest.fixture(autouse=True)
def add_replay_scripts(monkeypatch: pytest.MonkeyPatch, architecture35_scripts: None) -> None:
    docs = str(ROOT.parent / "issue367" / "tabicl")
    monkeypatch.setattr(sys, "path", [str(ROOT), docs, "scripts/mixture367", *sys.path])


def test_view_plan_rejects_repeated_windows_and_source_peers() -> None:
    draw = import_module("extension_draw")
    layout = [dict(source_sha256=str(i), offset=0) for i in range(10000)]
    order = [i * 4 + w for w in range(2) for i in range(10000)]
    orders = dict.fromkeys((36701, 36702), order)
    traces, seals = draw.plan(layout, orders)
    assert len(traces[36701]) == 20000
    assert seals[36701] == seals[36702]
    layout[1] = dict(layout[0])
    with pytest.raises(ValueError, match="window"):
        draw.plan(layout, orders)
    layout[1]["offset"] = 2
    with pytest.raises(ValueError, match="share"):
        draw.plan(layout, orders)


def test_check_consumed_rows() -> None:
    extra = import_module("extension_cache")
    ids: dict[str, Any] = {}
    low = (1 << 2048) - 1
    row = {"source_sha256": "a"}
    extra.check_rows(ids, row, low)
    with pytest.raises(ValueError, match="repeated"):
        extra.check_rows(ids, row, low << 2047)
    with pytest.raises(ValueError, match="repeated"):
        extra.check_rows(ids, row, low << 2049)
    extra.check_rows(ids, row, low << 2048)
    assert ids["a"].bit_count() == 4096


def test_probe_overlap_forgets_row_and_column_order_and_labels() -> None:
    import torch

    extra = import_module("extension_cache")
    x = torch.arange(256 * 4 * 3, dtype=torch.float32).reshape(256, 4, 3)
    problems = [(4, "regression", x, None)]
    assert extra.check_probes([], problems)["unique"] == 256
    masked = x[-1].flip((0, 1))
    signature = extra.overlap.key(masked.numpy())
    with pytest.raises(ValueError, match="overlaps"):
        extra.check_probes([{signature}], problems)
    with pytest.raises(ValueError, match="incomplete"):
        extra.check_probes([], problems[:-1])


@pytest.mark.parametrize("size", [1, 4, 5])
def test_first_half_before_reusing_a_source(size: int, monkeypatch: pytest.MonkeyPatch) -> None:
    draw = import_module("extension_draw")
    n = (size + 1) // 2
    members = [SimpleNamespace(key=i) for i in range(n)]
    positions = [(i, members[i % n]) for i in range(size)]

    def coordinates(rows: list[SimpleNamespace]) -> np.ndarray[Any, np.dtype[np.float64]]:
        return np.array([[int(r.key)] for r in rows], dtype=np.float64)

    def check_slot(old: SimpleNamespace, new: SimpleNamespace) -> None:
        assert old.key == new.key

    monkeypatch.setattr(draw.study, "check_slot", check_slot)
    monkeypatch.setattr(draw.design, "coordinates", coordinates)
    paired = draw.assign(positions, members, {i: [] for i in range(size)})
    assert [paired[i][1] for i in range(size)] == [0] * n + [2] * (size - n)
    assert [paired[i][0].key for i in range(size)] == [i % n for i in range(size)]
