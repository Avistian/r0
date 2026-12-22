"""Transfer the committed checkpoint generations, new snapshots and journal suffix."""

import gzip
import json
import os
import re
import shutil
import tempfile
from pathlib import Path

from graph_supply import checkpoint_store, deferred, on_track
from rehearsal import budget

# Checkpoint files keep their normal per-file limit. Only the concatenated
# local journal can grow beyond that limit.
MAX_SUFFIX = 4 << 30


class Directory:
    """Verify local copies with the same streaming size and digest checks as a delivery."""

    def __init__(self, path):
        self.root = path.resolve(strict=True)

    def read_file(self, name):
        source = self.root / name
        if (
            not source.is_relative_to(self.root)
            or not source.is_file()
            or source.resolve() != source
        ):
            raise ValueError("unexpected evidence source")
        with source.open("rb") as stream:
            while chunk := stream.read(1 << 20):
                yield chunk


def _files(stage):
    index = stage / "latest.json"
    batches = stage / "reviews" / "index.json"
    files = {
        "latest.json": on_track.file_digest(index),
        "reviews/index.json": on_track.file_digest(batches),
    }
    for entry in json.loads(index.read_bytes()).values():
        if entry:
            files[entry["name"]] = entry["sha256"]
    for entry in json.loads(batches.read_bytes())["requests"]:
        path = on_track._path(stage / "reviews", entry["step"])
        if path.exists():
            files[path.relative_to(stage).as_posix()] = entry["sha256"]
    return files


def export(storage, packet):
    """The worker stores one contiguous suffix. The hashed prefix ends before its save log."""
    stage = storage / packet["stage"]
    job = storage / packet["job"]
    journal = stage / "events.jsonl"
    prefix = packet["parent_bytes"]
    length = journal.stat().st_size - prefix
    if journal.is_symlink() or prefix < 0 or not 0 < length <= MAX_SUFFIX:
        raise ValueError("unexpected journal suffix length")
    with (
        journal.open("rb") as src,
        gzip.open(job / "events.jsonl.gz", "xb", compresslevel=1) as dst,
    ):
        src.seek(prefix)
        shutil.copyfileobj(src, dst, 1 << 20)
        if dst.tell() != length:
            raise ValueError("journal changed during transfer")
    on_track._commit(job / "handoff.json", dict(files=_files(stage), length=length))


def _journal(source, current, target, prefix, length):
    if type(length) is not int or not 0 < length <= MAX_SUFFIX or source.is_symlink():
        raise ValueError("invalid journal transfer")
    with target.open("xb") as out:
        if prefix:
            with current.open("rb") as f:
                remaining = prefix
                while remaining:
                    data = f.read(min(remaining, 1 << 20))
                    if not data:
                        raise ValueError("missing journal prefix")
                    remaining -= len(data)
                    out.write(data)
        with gzip.open(source, "rb") as src:
            while chunk := src.read(1 << 20):
                if out.tell() + len(chunk) > prefix + length:
                    raise ValueError("oversized journal suffix")
                out.write(chunk)
        if out.tell() != prefix + length:
            raise ValueError("incomplete journal suffix")
        out.flush()
        os.fsync(out.fileno())


def _check(stage, packet, files, released):
    if _files(stage) != files:
        raise ValueError("unexpected checkpoint file set")
    state = checkpoint_store._load(stage, previous=False)
    marker = deferred.pending(state)
    if state["cursor"] != packet["cursor"] + packet["tables"] or marker["stage"] != packet["stage"]:
        raise ValueError("different committed training segment")
    index = json.loads((stage / "reviews" / "index.json").read_bytes())
    if index != {k: marker[k] for k in ("version", "stage", "requests", "complete")}:
        raise ValueError("changed review requests")
    for r in marker["requests"]:
        name = on_track._path(stage / "reviews", r["step"]).relative_to(stage).as_posix()
        if r["sha256"] not in released and files.get(name) != r["sha256"]:
            raise ValueError("missing or different review snapshot")
    if budget.main_packet(packet):
        from .engine import Campaign

        Campaign(budget.require_campaign(packet)).check_resume(packet["stage"], state)


def _installed(folder, job, packet, files):
    """Recover both sides of an interrupted directory switch before fetching any bytes."""
    parked = job / "previous"
    if folder.is_symlink() or parked.is_symlink() or job.is_symlink():
        raise ValueError("unexpected link in transfer")
    if not folder.exists() and parked.exists():
        deferred.guard(parked)
        prior = checkpoint_store.latest(parked)[1]
        if (
            not packet["cursor"]
            or prior["sha256"] != packet["parents"][-1]
            or prior["cursor"] != packet["cursor"]
        ):
            raise ValueError("unexpected parked checkpoint")
        checkpoint_store._load(parked, previous=False)
        parked.rename(folder)
        checkpoint_store._sync(folder.parent)
    if not folder.exists() or on_track.file_digest(folder / "latest.json") != files["latest.json"]:
        return False
    deferred.guard(folder)
    archived = folder / "offline" / "released.json"
    if archived.is_symlink() or any(
        on_track.file_digest(folder / name) != sha for name, sha in files.items()
    ):
        raise ValueError("different previously delivered checkpoint")
    released = json.loads(archived.read_bytes()) if archived.exists() else {}
    _check(folder, packet, files, released)
    return True


def receive(root, packet, download):
    """Verify a fresh local tree before switching the active checkpoint directory."""
    stage = packet["stage"]
    folder = root / stage
    job = root / packet["job"]
    transfer = json.loads((job / "handoff.json").read_bytes())
    files = transfer["files"]
    allowed = r"latest\.json|stage-[0-3]\.pt|reviews/(index\.json|review-[0-9]{9}\.pt)"
    if "latest.json" not in files or any(not re.fullmatch(allowed, name) for name in files):
        raise ValueError("unsafe checkpoint filename")
    if _installed(folder, job, packet, files):
        return
    prefix = packet["parent_bytes"]
    released = {}
    if folder.is_symlink() or folder.exists() != bool(packet["cursor"]):
        raise ValueError("unexpected local stage")
    if folder.exists():
        deferred.guard(folder)
        prior = checkpoint_store.latest(folder)[1]
        if prior["sha256"] != packet["parents"][-1] or prior["cursor"] != packet["cursor"]:
            raise ValueError("different local checkpoint")
        state = checkpoint_store._load(folder, previous=False)
        if state["journal"]["bytes"] != prefix:
            raise ValueError("different journal prefix")
        if budget.main_packet(packet):
            receipt = deferred.read(folder, prior["sha256"])
            if receipt != packet["approvals"][stage]:
                raise ValueError("different approved review prefix")
            deferred.approved(state, prior["sha256"], receipt, final=False)
            released = deferred.released(state["journal"]["validation"], receipt)
    elif prefix:
        raise ValueError("unexpected initial journal prefix")
    with tempfile.TemporaryDirectory(dir=root) as work:
        new = Path(work) / stage
        new.mkdir()
        (new / "reviews").mkdir()
        for name, sha in files.items():
            previous = folder / name
            path = new / name
            if previous.is_file() and on_track.file_digest(previous) == sha:
                os.link(previous, path)
            else:
                download(f"{stage}/{name}", sha, path)
                if on_track.file_digest(path) != sha:
                    raise ValueError("incorrect checkpoint copy")
        _journal(
            job / "events.jsonl.gz",
            folder / "events.jsonl",
            new / "events.jsonl",
            prefix,
            transfer["length"],
        )
        _check(new, packet, files, released)
        if not folder.exists():
            new.rename(folder)
            checkpoint_store._sync(root)
            return
        _switch(folder, new, job, released)


def _switch(folder, new, job, released):
    # The old trainer tree and the incoming files coexist until the last rename.
    # Preserve the local CPU receipts. Leave foreign data untouched.
    owned = set(_files(folder)) | {"events.jsonl"}
    for path in folder.rglob("*"):
        name = path.relative_to(folder).as_posix()
        if path.is_symlink() or (
            name not in owned
            and name not in ("reviews", "offline")
            and not name.startswith("offline/")
        ):
            raise ValueError("unexpected file in managed checkpoint directory")
    if (folder / "offline").is_dir():
        shutil.copytree(folder / "offline", new / "offline", copy_function=os.link)
        if released:
            on_track._commit(new / "offline" / "released.json", released)
    old = job / "previous"
    if old.exists() or old.is_symlink():
        raise ValueError("previous checkpoint already parked")
    folder.rename(old)
    try:
        new.rename(folder)
    except BaseException:
        old.rename(folder)
        raise
    checkpoint_store._sync(folder.parent)
    shutil.rmtree(old)
