"""Pack exactly one verified synthetic index and its two validation panels, offline."""

import argparse
import hashlib
import json
import re
import zipfile
from pathlib import Path

from . import typed_schedule

MAX_TABLE = 16 << 20
META = ("index.json", "monitors.json")
MEMBER = re.compile(r"(?:(?:native|history|nine-wide|equal-weight)/pool/)?ready/[0-9a-f]{64}\.npz")


def check_file(path, expected):
    if path.is_symlink() or not path.is_file():
        raise ValueError("unexpected archive path")
    with path.open("rb") as f:
        actual = hashlib.file_digest(f, "sha256").hexdigest()
    if actual != expected:
        raise ValueError("different synthetic archive digest")


def metadata(rows, validation, index):
    held = typed_schedule.monitors(validation)
    held_rows = [r for key in typed_schedule.MONITORS for r in held[key]]
    exclude = {r[k] for r in held_rows for k in typed_schedule.KEYS}
    version = rows[0].get("blend", typed_schedule.VERSION) if rows else None
    typed_schedule.training(rows, index, 36701, exclude=exclude, version=version)
    selected = {f"ready/{r['identity']}.npz": r["sha256"] for r in rows}
    for r in held_rows:
        selected[f"{r['arm']}/pool/ready/{r['identity']}.npz"] = r["sha256"]
    if len(selected) != 10160:
        raise ValueError("incomplete synthetic archive")
    headers = {
        key: json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
        for key, value in zip(META, (rows, held), strict=True)
    }
    return headers, selected


def check_paths(meta, expected):
    if tuple(meta) != META or any(not MEMBER.fullmatch(name) for name in expected):
        raise ValueError("unexpected synthetic path")


def check_table(data, checksum):
    if len(data) > MAX_TABLE or hashlib.sha256(data).hexdigest() != checksum:
        raise ValueError("unmatched synthetic table digest")


def write(root, path, meta, expected):
    """Use a fixed timestamp and only the checked bytes, without file system metadata."""
    check_paths(meta, expected)
    base = root.resolve()
    with zipfile.ZipFile(path, "x", allowZip64=True) as z:
        for name, data in meta.items():
            z.writestr(zipfile.ZipInfo(name), data)
        for i, (name, checksum) in enumerate(expected.items(), 1):
            item = base / name
            if item.resolve() != item or not item.is_file() or item.stat().st_size > MAX_TABLE:
                raise ValueError("unsafe or unexpected table path")
            data = item.read_bytes()
            check_table(data, checksum)
            z.writestr(zipfile.ZipInfo(name), data)
            if i % 1000 == 0:
                print(f"stage=pack tables={i}/{len(expected)}", flush=True)


def checked_read(z, name):
    member = z.getinfo(name)
    if (
        member.compress_type != zipfile.ZIP_STORED
        or member.file_size != member.compress_size
        or not 0 < member.file_size <= MAX_TABLE
    ):
        raise ValueError("unexpected archive entry")
    return z.read(member)


def restore(z, out, meta, expected):
    """Verify all bytes and names. With no destination perform an offline check only."""
    check_paths(meta, expected)
    if z.namelist() != [*meta, *expected]:
        raise ValueError("different or duplicate archive members")
    if out is not None:
        out.mkdir(exist_ok=False)
    for name, value in meta.items():
        if checked_read(z, name) != value:
            raise ValueError("noncanonical archive metadata")
        if out is not None:
            (out / name).write_bytes(value)
    for i, (name, checksum) in enumerate(expected.items(), 1):
        block = checked_read(z, name)
        check_table(block, checksum)
        if out is None:
            continue
        file = out / name
        file.parent.mkdir(exist_ok=True, parents=True)
        with file.open("xb") as stream:
            stream.write(block)
        if i % 1000 == 0 or i == len(expected):
            print(f"stage=staging files={i}/{len(expected)}", flush=True)


def stage(path, out, index, checksum):
    check_file(path, checksum)
    with zipfile.ZipFile(path) as z:
        rows, held = (json.loads(checked_read(z, k)) for k in META)
        meta, expected = metadata(rows, held, index)
        restore(z, out, meta, expected)


def pack(pool, out):
    receipt = json.loads((pool / "receipt.json").read_bytes())
    if (
        receipt["split"] != "synthetic training"
        or receipt["diagnostic_only"] is not True
        or receipt["program"]["version"] not in typed_schedule.VERSIONS
        or receipt["validation_sha256"] != typed_schedule.MONITORS
    ):
        raise ValueError("expected an offline verified graph publication")
    index = receipt["index_sha256"]
    rows, held = (json.loads((pool / k).read_bytes()) for k in META)
    if not rows or rows[0].get("blend", typed_schedule.VERSION) != receipt["program"]["version"]:
        raise ValueError("different synthetic training version")
    meta, expected = metadata(rows, held, index)
    write(pool, out, meta, expected)
    with out.open("rb") as f:
        checksum = hashlib.file_digest(f, "sha256").hexdigest()
    print(
        json.dumps(
            dict(index=index, archive=checksum, files=len(expected), size=out.stat().st_size)
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pool", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    pack(**vars(parser.parse_args()))
