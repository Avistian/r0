"""Bind recorded variable batches to the values observed at the learner boundary."""

import hashlib
import re
import struct

VERSION = "prepared-table-sha256-v1"


def cpu_bytes(batch):
    """Track the owned, normalized tensors, including writes through NumPy aliases."""
    digest = hashlib.sha256()
    for tensor in (batch.values, batch.support, batch.labels):
        array = tensor.detach().numpy()
        if not array.flags.c_contiguous:
            raise ValueError("invalid prepared tensor layout")
        digest.update(repr((array.dtype.str, array.shape)).encode("ascii"))
        digest.update(memoryview(array).cast("B"))
    return digest.digest()


def digest(batch, *, expected=None):
    """Cover both arrays of labels, feature bytes and the complete ordered identity."""
    h = hashlib.sha256(VERSION.encode("ascii"))
    for a in (batch.values, batch.support, batch.labels):
        if not a.flags.c_contiguous or len(a) != len(batch.records) or a.dtype.hasobject:
            raise ValueError("invalid input digest layout")
        h.update(repr((a.dtype.str, a.shape)).encode("ascii"))
        h.update(memoryview(a).cast("B"))
    for r in batch.records:
        h.update(
            struct.pack("!QQIdd", r["slot"], r["address"], r["classes"], r["location"], r["scale"])
        )
    result = h.hexdigest()
    if expected is not None and expected != result:
        raise ValueError("replayed input digest differs from the original learner batch")
    return result


class Schedule:
    """A retained, independently audited receipt supplies page grants and delivery order.

    This is a replay of a complete window. A fresh run has no reference bytes.
    A retry may use a different CPU host. Never count that as exact recovery
    unless the incoming tensors also match, before passing each batch to CUDA.
    """

    def __init__(self, case, rows):
        groups = case.series()
        order = []
        digests = {}
        grants = []
        for r in rows:
            if r["section"] == "grant":
                grants.append(dict(r))
            if r["section"] != "update":
                continue
            gid = r["gid"]
            mark = r.get("input_sha256")
            if (
                type(gid) is not int
                or not 0 <= gid < min(len(groups), case.pages + len(order))
                or gid in digests
                or tuple(r["slots"]) != groups[gid].slots
                or not isinstance(mark, str)
                or re.fullmatch(r"[a-f0-9]{64}", mark) is None
            ):
                raise ValueError("invalid replay group or digest")
            digests[gid] = mark
            order.append(gid)
        if len(order) != len(groups):
            raise ValueError("incomplete replay window")
        self.case = case
        self.order = tuple(order)
        self.grants = tuple(grants)
        self._digests = digests

    def expected(self, gid):
        return self._digests[gid]
