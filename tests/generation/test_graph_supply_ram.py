"""Keep RAM charge assumptions independent from forked worker RSS."""

import sys
from importlib import import_module
from pathlib import Path

import pytest


@pytest.mark.parametrize("version", ["v1", "v2"])
def test_peak_is_authoritative_only_for_a_matching_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, version: str
) -> None:
    monkeypatch.setattr(sys, "path", ["scripts", *sys.path])
    sample = import_module("graph_supply.host_memory").snapshot
    for pid in (1, 2):
        parent = tmp_path / f"proc/{pid}"
        parent.mkdir(parents=True)
        (parent / "statm").write_text("256 64 32")
        (parent / "smaps_rollup").write_text("Rss: 123 kB\nPss: 100 kB\nPss_File: 90 kB\n")
    root = tmp_path / "sys/fs/cgroup"
    paths = (
        ["memory.peak", "memory.current", "memory.max"]
        if version == "v2"
        else [
            "memory/memory.max_usage_in_bytes",
            "memory/memory.usage_in_bytes",
            "memory/memory.limit_in_bytes",
        ]
    )
    for field, n in zip(paths, [600000, 420000, 1000000], strict=True):
        (root / field).parent.mkdir(parents=True, exist_ok=True)
        (root / field).write_text(str(n))
    s = sample(1, [1, 2], 1000000, root=tmp_path)
    assert s["bound_matches"]
    assert s["peak"] == 600000
    assert s["current"] == 420000
    assert s["pss"] == 204800
    assert s["cgroup"] == version
    assert s["rss"] > s["pss"]
    (root / paths[-1]).write_text("max")
    s = sample(2, [1, 2, 3], 1000000, root=tmp_path)
    assert not s["bound_matches"]
    assert s["pss"] is None
    assert s["rss"] is None
    assert s["pss_processes"] == 2
    assert s["rss_processes"] == 2
    with pytest.raises(ValueError, match="process list"):
        sample(2, [2, 2], 1000000, root=tmp_path)
