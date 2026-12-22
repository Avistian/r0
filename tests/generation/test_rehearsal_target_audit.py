"""Only counted, verified output from the bounded run can enter a comparison."""

import gzip
import json
import sys
from importlib import import_module
from pathlib import Path
from typing import Any

import pytest


@pytest.fixture
def check(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setattr(sys, "path", ["scripts", "scripts/mixture366", *sys.path])
    return import_module("rehearsal.target_audit")


@pytest.mark.parametrize("compressed", [True, False])
def test_reconcile_only_current_segment(check: Any, tmp_path: Path, compressed: bool) -> None:
    q = dict(
        version=check.targets.VERSION,
        bound=32,
        tables=2,
        queries=2 * (128 - check.demand.context_size(128)),
        max_address=3,
        max_abs_z=7,
        zero_pinball=2,
        bounded_zero_pinball=2,
        scale=1,
        above_fp32=0,
        bounded_queries=0,
        bounded_tables=0,
        over_10=0,
        over_1k=0,
    )
    packet = dict(cursor=100, tables=3, stage="B", arm="pretrain" if compressed else "rising")
    rows = [
        dict(classification=False, count=2, rows=128, addresses=[3, 4], input_sha256="q"),
        dict(classification=True, count=1, rows=128, addresses=[5], input_sha256="r"),
    ]

    def write(fields: object) -> None:
        events = [
            dict(section="update", cursor=100),
            dict(rows[0], section="update", cursor=102, stage="B", query_stats=fields),
            dict(rows[1], section="update", cursor=103, stage="B", query_stats={}),
        ]
        data = "".join(json.dumps(v) + "\n" for v in events)
        if compressed:
            (tmp_path / "events.jsonl.gz").write_bytes(gzip.compress(data.encode()))
        else:
            (tmp_path / "events.jsonl").write_text(data)

    write(q)
    result = check.segment(tmp_path, packet, {}, rows)
    assert result["queries"] == q["queries"]
    assert result["bounded_tables"] == 0
    for change in (
        dict(queries=9),
        dict(bounded_tables=1),
        dict(max_address=5),
        dict(version="other"),
    ):
        write({**q, **change})
        with pytest.raises(ValueError, match="target"):
            check.segment(tmp_path, packet, {}, rows)
    write(dict(q, bounded_tables=1, bounded_queries=1, over_10=1, max_abs_z=543))
    with pytest.raises(ValueError, match="missing"):
        check.segment(tmp_path, packet, {}, rows)
    write(q)
    with pytest.raises(ValueError, match="target"):
        check.segment(tmp_path, packet, {}, rows[::-1])
