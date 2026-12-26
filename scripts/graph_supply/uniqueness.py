"""Refuse repeated prepared features while a producer still owns the slot.

The learner retains the only full history. A read-only local pipe answers
membership queries. The single farm coordinator also holds reservations for
pages not yet acknowledged by the learner. Final admission is independent.
"""

import hashlib
import struct
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from threading import Event

import numpy as np


def fingerprint(values):
    """Match the learner's canonical matrix, including shape and signed zero."""
    if values.ndim != 2 or values.dtype != np.float32:
        raise ValueError("invalid prepared feature matrix")
    # Keep temporary storage bounded on a 60k x 512 table.
    h = hashlib.sha256(struct.pack("!II", *values.shape))
    for start in range(0, len(values), 4096):
        # A strided view is valid on the producer side. Pages.write copies
        # logical values into the learner's contiguous C-order page.
        part = values[start : start + 4096].copy(order="C")
        part[part == 0] = 0
        h.update(memoryview(part).cast("B"))
    return h.hexdigest()


def _reply(pipe, stop, seen):
    pipe.send(("history", len(seen)))
    while not stop.is_set():
        if not pipe.poll(0.1):
            continue
        try:
            key = pipe.recv_bytes(32)
        except EOFError:
            return
        if len(key) != 32:
            raise ValueError("invalid feature query")
        pipe.send_bytes(key + bytes([key in seen]))


@contextmanager
def history(pipe, unique):
    """Start after restore, before warmup. Never let a query mutate the learner."""
    stop = Event()
    with ThreadPoolExecutor(max_workers=1) as pool:
        handle = pool.submit(_reply, pipe, stop, unique.seen)
        try:
            yield
        finally:
            stop.set()
            handle.result()


class Claims:
    """Only the producer coordinator can reserve or release a pending matrix."""

    def __init__(self, pipe, deadline, expected):
        self.pipe = pipe
        self.deadline = deadline
        self.pending = {}
        self.pages = {}
        self._wait()
        if pipe.recv() != ("history", expected):
            raise ValueError("wrong feature history at restore")

    def _wait(self):
        left = self.deadline - time.monotonic()
        if left <= 0 or not self.pipe.poll(left):
            raise TimeoutError("feature history deadline")

    def try_claim(self, gid, slot, digest):
        key = bytes.fromhex(digest)
        if len(key) != 32 or key.hex() != digest:
            raise ValueError("invalid feature claim")
        owner = gid, slot
        if key in self.pending:
            # Speculative trials can return out of order. Only the earliest
            # success for this one slot can reach the learner.
            return self.pending[key] == owner
        self.pipe.send_bytes(key)
        self._wait()
        reply = self.pipe.recv_bytes(33)
        if reply == key + b"\x01":
            return False
        if reply != key + b"\x00":
            raise ValueError("mismatched feature-history answer")
        self.pending[key] = owner
        self.pages.setdefault(gid, set()).add(key)
        return True

    def verify(self, gid, records):
        for record in records:
            key = bytes.fromhex(record["feature_key"])
            if self.pending.get(key) != (gid, record["slot"]):
                raise ValueError("unclaimed feature matrix")

    def release(self, gid):
        # The learner acknowledges only after rehashing and recording all
        # features, so a later claim will see the committed entry.
        for key in self.pages.pop(gid):
            del self.pending[key]


def request(pipe, slot, digest):
    pipe.send(("feature", (slot, digest)))
    reply = pipe.recv()
    if type(reply) is not bool:
        raise ValueError("invalid feature-claim reply")
    return reply


def screen(example, record, claim):
    """Run after existing eligibility filters, before reporting an acceptance."""
    if example is None or claim is None:
        return example, record
    if record["status"] != "accepted":
        raise ValueError("unexpected proposal result")
    key = fingerprint(example.values)
    row = dict(record, feature_key=key)
    if claim(row["slot"], key):
        return example, row
    return None, dict(row, status="refused", reason="duplicate_feature_matrix")
