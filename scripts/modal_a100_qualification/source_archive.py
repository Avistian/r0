"""Preserve Git file types across provider uploads of ordinary file contents."""

import hashlib
import json
import subprocess
import tarfile
from pathlib import Path, PurePosixPath
from typing import Any, cast


def archive_receipt(path: Path) -> dict[str, int | str]:
    with path.open("rb") as handle:
        sha = hashlib.file_digest(handle, "sha256").hexdigest()
    return {"bytes": path.stat().st_size, "sha256": sha}


def verify_source(source: Path, revision: str) -> dict[str, Any]:
    actual = subprocess.check_output(
        ["git", "-C", str(source), "rev-parse", "HEAD"], text=True
    ).strip()
    dirty = subprocess.check_output(
        ["git", "-C", str(source), "status", "--porcelain", "--untracked-files=all"], text=True
    ).splitlines()
    evidence = {
        "expected_revision": revision,
        "actual_revision": actual,
        "dirty_entries": dirty[:32],
        "dirty_entry_count": len(dirty),
    }
    if actual != revision or dirty:
        raise ValueError("frozen source identity changed: " + json.dumps(evidence, sort_keys=True))
    return evidence


def create_archive(source: Path, out: Path, revision: str) -> dict[str, int | str]:
    verify_source(source, revision)
    for path in source.rglob("*"):
        if path.is_symlink() and (
            path.readlink().is_absolute() or not path.resolve().is_relative_to(source.resolve())
        ):
            raise ValueError("source archive cannot contain absolute or external symlinks")

    def member(info: tarfile.TarInfo) -> tarfile.TarInfo:
        name = PurePosixPath(info.name)
        if (
            name.is_absolute()
            or ".." in name.parts
            or not (info.isfile() or info.isdir() or info.issym())
        ):
            raise ValueError("source archive contains unsafe member or hardlink")
        info.uid = info.gid = 0
        info.uname = info.gname = "root"
        return info

    # The source is a fresh local Git clone. Do not follow symlinks: Git stores
    # their target text and type, and provider directory uploads resolve them.
    with tarfile.open(out, "x", dereference=False) as archive:
        for path in sorted(source.iterdir()):
            archive.add(path, arcname=path.name, recursive=True, filter=member)
    verify_source(source, revision)
    return archive_receipt(out)


def verify_archive(path: Path, expected: object) -> str:
    if not isinstance(expected, dict):
        raise ValueError("missing frozen source archive identity; prepare a new packet")
    receipt = cast(dict[str, object], expected)
    if set(receipt) != {"bytes", "sha256"}:
        raise ValueError("missing frozen source archive identity; prepare a new packet")
    if archive_receipt(path) != receipt:
        raise ValueError("frozen source archive changed")
    value = receipt["sha256"]
    if (
        type(value) is not str
        or len(value) != 64
        or any(c not in "0123456789abcdef" for c in value)
    ):
        raise ValueError("invalid frozen source archive digest")
    return value
