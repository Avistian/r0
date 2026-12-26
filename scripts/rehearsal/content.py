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
        try:
            batch = {bytes.fromhex(k) for k in keys}
        except (ValueError, TypeError) as exc:
            raise ValueError("invalid input digest") from exc
        if any(len(k) != 32 for k in batch) or any(len(k) != 64 for k in keys):
            raise ValueError("invalid input digest")
        if len(batch) != len(keys) or not batch.isdisjoint(self.seen):
            raise ValueError(f"duplicate feature matrix after {before} unique tables")
        self.seen.update(batch)

    def admit(self, features, *, claims=None):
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
        if claims is not None and claims != keys:
            raise ValueError("producer claim differs from the learner features")
        self._insert(keys)
        return keys


def tails(batch):
    """Diagnose pinball spikes without screening, clipping or changing inputs.

    Regression uses support location and scale. The mean pinball loss of
    the identically zero quantile vector is exactly half the mean absolute
    standardized query target. These numbers are only written to the log.
    """
    if batch.records[0]["classes"]:
        return {}
    loc = np.array([r["location"] for r in batch.records], dtype=np.float64)
    scale = np.array([r["scale"] for r in batch.records], dtype=np.float64)
    if not (np.isfinite(scale) & (scale > 0)).all():
        raise ValueError("invalid regression scale")
    absolute = np.abs((batch.labels.astype(np.float64) - loc[:, None]) / scale[:, None])
    maxima = absolute.max(axis=1)
    worst = int(maxima.argmax())
    return dict(
        max_abs_z=float(maxima[worst]),
        zero_pinball=float(absolute.mean() / 2),
        max_address=batch.records[worst]["address"],
        scale=float(scale[worst]),
        over_1k=int((maxima > 1000).sum()),
        over_10=int((maxima > 10).sum()),
    )


class Pages(transport.Pages):
    """Fingerprint while the page is leased. Publish only keys actually consumed."""

    def __init__(self, case, fd, *, series, unique):
        super().__init__(case, fd, series=series)
        self.unique = unique
        self.pending = {}

    def read(self, group, job):
        batch = super().read(group, job)
        self.pending[job["gid"]] = self.unique.admit(batch.values), tails(batch)
        return batch


class BoundedPages(Pages):
    """Fingerprint the original page. Apply the label bound only to the learner copy."""

    def __init__(self, case, fd, *, series, unique, claimed=False):
        from .next_run import retain

        super().__init__(case, fd, series=series, unique=unique)
        self.worst = retain.Worst()
        self.claimed = claimed
        self.staging = None

    def read(self, group, job):
        if self.staging is not None or job["gid"] in self.pending:
            raise ValueError("unconsumed staging page")
        batch = transport.Pages.read(self, group, job)
        self.staging = job["gid"], batch
        return batch

    def prepare(self, batch):
        from .next_run import targets

        if self.staging is None or batch is not self.staging[1]:
            raise ValueError("different staging page")
        data, stats = targets.prepare(batch)
        self.worst.observe(batch, stats)
        claims = [r["feature_key"] for r in batch.records] if self.claimed else None
        self.pending[self.staging[0]] = self.unique.admit(batch.values, claims=claims), stats
        self.staging = None
        return data


def committed(root, marker, cursor):
    """Read only active branches of the hash-checked journal, including after rollback."""
    event_journal.verify(root, marker)
    remaining = cursor
    for row in event_journal.backwards(root / "events.jsonl", marker["bytes"], 0, cursor):
        keys = row["features"]
        if not keys or len(keys) != row["count"] or remaining != row["cursor"]:
            raise ValueError("missing content receipts")
        remaining -= len(keys)
        yield keys
    if remaining:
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
