"""Keep a verified census as a stream even when the learner has seen millions of tables."""

import hashlib
import json
import sys
import tracemalloc
from importlib import import_module
from pathlib import Path
from typing import Any

import pytest


@pytest.fixture
def content(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setattr(sys, "path", ["scripts", "scripts/mixture366", *sys.path])
    return import_module("rehearsal.content")


def test_content_receipts_follow_only_committed_branches(content: Any, tmp_path: Path) -> None:
    log = content.event_journal.Events(tmp_path)
    a, b, c = "a" * 64, "b" * 64, "c" * 64
    log.append(dict(section="update", cursor=1, count=1, features=[a]))
    good = log.seal()
    log.append(dict(section="update", cursor=2, count=1, features=[b]))
    log.append(dict(section="restored", cursor=1, parent_bytes=good["bytes"]))
    log.append(dict(section="update", cursor=2, count=1, features=[c]))
    later = log.seal()
    log.append(dict(section="update", cursor=3, count=1, features=[b]))
    seen = content.Unique(content.committed(tmp_path, later, 2))
    assert len(seen.seen) == 2
    assert all(len(entry) == 32 for entry in seen.seen)
    seen._insert([b])
    with pytest.raises(ValueError, match="duplicate"):
        seen._insert([c])
    with pytest.raises(ValueError, match="digest"):
        seen._insert(["w" * 64])
    with pytest.raises(ValueError, match="receipt|census"):
        list(content.committed(tmp_path, later, 3))


def test_resume_never_collects_all_serialized_event_payloads(content: Any, tmp_path: Path) -> None:
    path = tmp_path / "events.jsonl"
    with path.open("wb") as stream:
        for i in range(1, 801):
            data = dict(
                section="update", cursor=i, count=1, features=[f"{i:064x}"], padding="a" * 8000
            )
            stream.write((json.dumps(data) + "\n").encode())
    marker = dict(bytes=path.stat().st_size, sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    active = tracemalloc.is_tracing()
    if not active:
        tracemalloc.start()
    try:
        start = tracemalloc.get_traced_memory()[0]
        chunks = content.committed(tmp_path, marker, 800)
        first = next(chunks)
        assert tracemalloc.get_traced_memory()[0] - start < 1 << 20
        assert first == [f"{800:064x}"]
        assert sum(len(k) for k in chunks) == 799
    finally:
        if not active:
            tracemalloc.stop()
    with path.open("r+b") as stream:
        stream.write(b"!")
    with pytest.raises(ValueError, match="digest mismatch"):
        next(content.committed(tmp_path, marker, 800))


def test_generator_addresses_belong_to_their_stage_and_recorded_overflow_pages(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from types import SimpleNamespace

    monkeypatch.setattr(sys, "path", ["scripts", "scripts/mixture366", *sys.path])
    audit = import_module("rehearsal.audit")
    bounds = import_module("graph_supply.campaign")
    first = 36_400_000
    base = bounds.start(first)
    case = SimpleNamespace(offset=base, count=200, seed=10, series=lambda: [0])
    out: list[Any] = []
    ledger = bounds.Ledger(base, 200, out.append)
    addr = ledger.grant(3, 1)
    series = import_module("graph_supply.relay").Series((case,))
    accepted = {addr: dict(gid=0, slot=3, attempt=16)}
    audit.verify_addresses(series, first, accepted, out)
    for wrong in (addr - 1, bounds.start(first - 1), base + 3 * bounds.PAGE_STRIDE):
        with pytest.raises(ValueError, match="address"):
            audit.verify_addresses(series, first, {wrong: accepted[addr]}, out)
    with pytest.raises(ValueError, match="address"):
        audit.verify_addresses(series, first + 200, accepted, out)
