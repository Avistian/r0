"""Persist the training events that justify each paired checkpoint.

The checkpoint contains the byte count and hash of its own durable prefix.
Later observations can follow it, including an explicit recovery from an
older checkpoint. Never let a later event authorize a missing earlier one.
"""

import hashlib
import json
import mmap
import os
import tempfile


def _prefix(path, size):
    if path.is_symlink() or type(size) is not int or size < 0:
        raise ValueError("invalid stage journal")
    digest = hashlib.sha256()
    if size:
        if not path.is_file():
            raise ValueError("missing stage journal")
        with path.open("rb") as stream:
            remaining = size
            while remaining:
                chunk = stream.read(min(remaining, 1 << 20))
                if not chunk:
                    raise ValueError("incomplete stage journal")
                remaining -= len(chunk)
                digest.update(chunk)
            if not chunk.endswith(b"\n"):
                raise ValueError("incomplete stage journal record")
    return digest


def verify(root, marker):
    digest = _prefix(root / "events.jsonl", marker["bytes"])
    if digest.hexdigest() != marker["sha256"]:
        raise ValueError("stage journal digest mismatch")


def backwards(path, length, begin, end):
    """Follow committed byte prefixes, skipping abandoned branches even at the same cursor."""
    with (
        path.open("rb") as stream,
        mmap.mmap(stream.fileno(), length, access=mmap.ACCESS_READ) as data,
    ):
        while length:
            if data[length - 1] != 10:
                raise ValueError("invalid stage journal boundary")
            start = data.rfind(b"\n", 0, length - 1) + 1
            event = json.loads(data[start:length])
            length = start
            cursor = event["cursor"]
            if event["section"] == "restored":
                parent = event.get("parent_bytes")
                if type(parent) is not int or not 0 < parent <= start:
                    raise ValueError("missing or invalid stage journal parent")
                length = parent
            elif event["section"] == "update":
                if cursor <= begin:
                    break
                if cursor <= end:
                    yield event


def _selected(path, length, begin, end):
    rows = list(backwards(path, length, begin, end))
    rows.reverse()
    return rows


def replay(root, marker, begin, series):
    """Convert a verified learner prefix to the same format as a feeder replay."""
    rows = _selected(root / "events.jsonl", marker["bytes"], begin, begin + series.total)
    events = []
    grants = []
    cursor = begin
    for i, row in enumerate(rows):
        segment = series.index(i)
        case = series.cases[segment]
        cursor += row["count"]
        if (
            row.get("offset") != case.offset
            or row.get("seed") != case.seed
            or row["cursor"] != cursor
            or len(row["addresses"]) != len(row["slots"])
            or row["count"] != len(row["slots"])
        ):
            raise ValueError("missing or inconsistent online input receipt")
        base = series.ends[segment - 1] if segment else 0
        events.append(dict(row, gid=base + row["gid"]))
        for grant in row["grants"]:
            grants.append(dict(grant, segment=segment) if len(series.cases) > 1 else grant)
    if cursor != begin + series.total:
        raise ValueError("incomplete online receipt")
    # Delivery is ready-first, while overflow pages were granted in allocation order.
    grants.sort(key=lambda r: r["first"])
    series.ledgers(None, grants, strict=True)
    return series.replay(grants + events)


class Events:
    """One writer. Hash only newly appended events between durable markers."""

    def __init__(self, root):
        self.path = root / "events.jsonl"
        self.size = self.path.stat().st_size if self.path.exists() else 0
        self.torn_bytes = 0
        if self.size:
            self._protect_tail(root)
        self.digest = _prefix(self.path, self.size)

    def _protect_tail(self, root):
        # Called only after verifying the checkpoint's complete durable prefix.
        if self.path.is_symlink() or not self.path.is_file():
            raise ValueError("invalid stage journal")
        with self.path.open("r+b") as stream:
            stream.seek(max(0, self.size - (1 << 20)))
            tail = stream.read()
            if tail.endswith(b"\n"):
                return
            if b"\n" not in tail:
                raise ValueError("oversized incomplete stage journal record")
            partial = tail.rsplit(b"\n", 1)[1]
            with tempfile.NamedTemporaryFile(dir=root, prefix="interrupted-", delete=False) as copy:
                copy.write(partial)
                copy.flush()
                os.fsync(copy.fileno())
            self.torn_bytes = len(partial)
            self.size -= self.torn_bytes
            stream.truncate(self.size)

    def append(self, event):
        payload = (json.dumps(event, allow_nan=False) + "\n").encode()
        with self.path.open("ab") as stream:
            if stream.tell() != self.size:
                raise ValueError("stage journal changed while training")
            stream.write(payload)
        self.size += len(payload)
        self.digest.update(payload)

    def seal(self):
        with self.path.open("rb") as stream:
            if os.fstat(stream.fileno()).st_size != self.size:
                raise ValueError("stage journal changed before publication")
            os.fsync(stream.fileno())
        return dict(bytes=self.size, sha256=self.digest.hexdigest())
