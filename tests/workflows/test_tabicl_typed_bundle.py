"""An offline synthetic bundle contains only the enumerated, hashed training files."""

import hashlib
import sys
import zipfile
from importlib import import_module
from pathlib import Path
from types import ModuleType

import pytest


@pytest.fixture
def bundle(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    scripts = Path(__file__).parents[2] / "scripts"
    monkeypatch.setattr(sys, "path", [str(scripts), *sys.path])
    return import_module("mixture367.typed_bundle")


def sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def test_only_selected_hashed_payloads_can_leave_the_pool(
    bundle: ModuleType, tmp_path: Path
) -> None:
    root = tmp_path / "input"
    root.mkdir()
    x = "ready/" + "a" * 64 + ".npz"
    y = "native/pool/ready/" + "b" * 64 + ".npz"
    expected = {x: sha(b"training"), y: sha(b"monitor")}
    for name, value in ((x, b"training"), (y, b"monitor")):
        (root / name).parent.mkdir(parents=True)
        (root / name).write_bytes(value)
    (root / "unrelated.txt").write_bytes(b"not in index")
    (root / "ready/other.npz").write_bytes(b"not in index")
    metadata = {"index.json": b"[]", "monitors.json": b"{}"}
    first = tmp_path / "one.zip"
    second = tmp_path / "two.zip"
    bundle.write(root, first, metadata, expected)
    bundle.write(root, second, metadata, expected)
    assert first.read_bytes() == second.read_bytes()
    restored = tmp_path / "restored"
    with zipfile.ZipFile(first) as z:
        assert set(z.namelist()) == {*metadata, *expected}
        bundle.restore(z, restored, metadata, expected)
    assert (restored / x).read_bytes() == b"training"
    assert (restored / y).read_bytes() == b"monitor"
    with pytest.raises(ValueError, match="digest"):
        bundle.check_file(first, "0" * 64)
    bundle.check_file(first, sha(first.read_bytes()))
    (root / x).write_bytes(b"different")
    with pytest.raises(ValueError, match="digest"):
        bundle.write(root, tmp_path / "different.zip", metadata, expected)
    (root / x).unlink()
    (root / x).symlink_to(root / y)
    with pytest.raises(ValueError, match="path"):
        bundle.write(root, tmp_path / "link.zip", metadata, {x: expected[y]})


def test_refuse_an_unexpected_or_unsafe_member(bundle: ModuleType, tmp_path: Path) -> None:
    key = "ready/" + "a" * 64 + ".npz"
    metadata = {"index.json": b"[]", "monitors.json": b"{}"}
    expected = {key: sha(b"training")}
    path = tmp_path / "add.zip"
    with zipfile.ZipFile(path, "x") as z:
        for name, value in metadata.items():
            z.writestr(name, value)
        z.writestr(key, b"training")
        z.writestr("../other", b"unknown")
    with zipfile.ZipFile(path) as z, pytest.raises(ValueError, match="members"):
        bundle.restore(z, tmp_path / "bad", metadata, expected)
    assert not (tmp_path / "other").exists()
    for name in ("../other", "ready/x.npz", "/absolute", "subfolder/receipt.json"):
        with pytest.raises(ValueError, match="path"):
            bundle.write(tmp_path, tmp_path / "bad.zip", metadata, {name: sha(b"X")})
