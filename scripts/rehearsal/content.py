"""Independent counts for learner inputs and for the functions that produced them."""

import hashlib
import struct
from collections import Counter, defaultdict

import numpy as np
from graph_supply import event_journal, reuse, transport


class Unique:
    """Hash the exact X that the learner sees, excluding labels and all provenance."""

    def __init__(self, chunks=()):
        self.seen = set()
        for keys in chunks:
            self._insert(keys)

    def _insert(self, keys):
        before = len(self.seen)
        if any(len(k) != 64 for k in keys):
            raise ValueError("invalid input digest")
        batch = set(keys)
        if len(batch) != len(keys) or not batch.isdisjoint(self.seen):
            raise ValueError(f"duplicate feature matrix after {before} unique tables")
        self.seen.update(batch)

    def admit(self, features):
        if features.ndim != 3 or features.dtype != np.float32 or not features.flags.c_contiguous:
            raise ValueError("invalid prepared table layout")
        # Work on a private copy. +0 and -0 represent the same value.
        base = hashlib.sha256(struct.pack("!II", *features.shape[1:]))
        values = features.copy()
        values[values == 0] = 0
        keys = []
        for x in values:
            h = base.copy()
            h.update(memoryview(x).cast("B"))
            keys.append(h.hexdigest())
        self._insert(keys)
        return keys


class Pages(transport.Pages):
    """Fingerprint while the page is leased. Publish only keys actually consumed."""

    def __init__(self, case, fd, *, series, unique):
        super().__init__(case, fd, series=series)
        self.unique = unique
        self.pending = {}

    def read(self, group, job):
        batch = super().read(group, job)
        self.pending[job["gid"]] = self.unique.admit(batch.values)
        return batch


def committed(root, marker, cursor):
    """Read only active branches of the hash-checked journal, including after rollback."""
    event_journal.verify(root, marker)
    consumed = 0
    for row in event_journal._selected(root / "events.jsonl", marker["bytes"], 0, cursor):
        keys = row["features"]
        consumed += len(keys)
        if len(keys) != row["count"] or consumed != row["cursor"]:
            raise ValueError("missing content receipts")
        yield keys
    if consumed != cursor:
        raise ValueError("incomplete unique input census")


def count(records):
    """Count graph origins, rejecting repeated or missing draw numbers within each fit."""
    parts, addresses, equal = defaultdict(list), set(), 0
    for r in records:
        a = r["address"]
        if a in addresses:
            raise ValueError("repeated address")
        addresses.add(a)
        if r["group"] == "equal":
            equal += 1
        else:
            origin = r.get("origin", a)
            part = r.get("part", 0)
            if (part != 0 and a <= origin) or (part == 0 and a != origin):
                raise ValueError("invalid graph origin")
            parts[origin].append(part)
    draws = Counter()
    for values in parts.values():
        n = len(values)
        if n > reuse.DRAWS or sorted(values) != list(range(n)):
            raise ValueError("missing or repeated graph draw")
        draws[n] += 1
    return dict(
        equal=equal,
        fits=len(parts),
        additional=len(addresses) - equal - len(parts),
        draws=dict(draws),
    )
