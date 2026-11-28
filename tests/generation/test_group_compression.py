"""Lossless storage compression preserves payloads, identities and byte guards."""

import zipfile
from pathlib import Path

import pytest

from r0.modules import generation as g
from r0.modules import priors as p


def test_deflate_preserves_every_member_and_loaded_task(tmp_path: Path) -> None:
    task = p.generate_linear(p.LinearRecipe(), seed=5, task_id=3)
    stored, compressed = tmp_path / "stored.zip", tmp_path / "compressed.zip"
    a = g.save_group(stored, [(3, task)], max_bytes=1_000_000, compression="stored")
    b = g.save_group(compressed, [(3, task)], max_bytes=1_000_000)
    assert b.size_bytes < a.size_bytes
    assert a.task_ids == b.task_ids
    with zipfile.ZipFile(stored) as left, zipfile.ZipFile(compressed) as right:
        assert left.namelist() == right.namelist()
        for name in left.namelist():
            assert left.read(name) == right.read(name)
            assert left.getinfo(name).compress_type == zipfile.ZIP_STORED
            assert right.getinfo(name).compress_type == zipfile.ZIP_DEFLATED
    assert g.verify_group(stored) == a
    assert g.verify_group(compressed) == b
    expected = g.task_content_signature(task)
    assert g.task_content_signature(next(g.load_group(stored))) == expected
    assert g.task_content_signature(next(g.load_group(compressed))) == expected


@pytest.mark.parametrize("compression", ["stored", "deflate"])
def test_limits_leave_no_receipt_or_oversized_archive(tmp_path: Path, compression: str) -> None:
    task = p.generate_linear(p.LinearRecipe(rows=512, context_rows=256), seed=5, task_id=3)
    path = tmp_path / "bounded.zip"
    with pytest.raises(ValueError, match="byte limit"):
        g.save_group(path, [(3, task)], max_bytes=4096, compression=compression)
    assert path.stat().st_size <= 4096
    assert not path.with_suffix(".json").exists()


def test_unknown_compression_rejects_before_creating_output(tmp_path: Path) -> None:
    path = tmp_path / "invalid.zip"
    with pytest.raises(ValueError, match="compression"):
        g.save_group(path, [], max_bytes=4096, compression="unknown")
    assert not path.exists()


@pytest.mark.parametrize("compression", ["stored", "deflate"])
def test_limit_after_completed_task_keeps_directory_within_budget(
    tmp_path: Path, compression: str
) -> None:
    first = p.generate_linear(p.LinearRecipe(), seed=5, task_id=3)
    second = p.generate_linear(p.LinearRecipe(), seed=5, task_id=4)
    size = g.save_group(
        tmp_path / "one.zip", [(3, first)], max_bytes=1_000_000, compression=compression
    ).size_bytes
    path = tmp_path / "two.zip"
    budget = max(4096, size + 1024)
    with pytest.raises(ValueError, match="byte limit"):
        g.save_group(path, [(3, first), (4, second)], max_bytes=budget, compression=compression)
    assert path.stat().st_size <= budget
    assert not path.with_suffix(".json").exists()
