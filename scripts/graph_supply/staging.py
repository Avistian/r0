"""Bound a deeper long-stage queue without reserving the largest shape in every slot.

A logical page owns one ordinary reusable buffer. Each group above the
selected size threshold gets its own, disjoint extent for the lifetime
of this chain. Neither choice depends on worker completion order.
"""

from dataclasses import dataclass

ALIGN = 4096
MAX_PAGES = 128
BASE_PAGES = 64


@dataclass(frozen=True)
class Layout:
    size: int
    stride: int
    offsets: tuple
    shapes: tuple

    def position(self, page, gid, n, f, b):
        if type(gid) is not int or not 0 <= gid < len(self.shapes):
            raise ValueError("unplanned staging group")
        if self.shapes[gid] != (n, f, b):
            raise ValueError("unexpected staging shape")
        start = self.offsets[gid]
        return start if start is not None else page * self.stride


def layout(case, series):
    if case.stage == "A" or case.pages <= BASE_PAGES:
        return None
    if (
        type(case.pages) is not int
        or case.pages > MAX_PAGES
        or series is None
        or case not in series.cases
        or not series.groups
        or case.stage not in ("B", "C")
    ):
        raise ValueError("invalid number of staging pages or missing long-stage chain")
    shapes = tuple((g.rows, g.width, len(g.slots)) for g in series.groups)
    # Reserve 64-bit targets even when actual regression labels are 32-bit.
    sizes = [((n * (4 * f + 8) * b + ALIGN - 1) // ALIGN) * ALIGN for n, f, b in shapes]
    if min(sizes) <= 0 or max(sizes) > case.page_bytes:
        raise ValueError("invalid staging shape size")
    # At stride zero all storage is private. When the stride reaches
    # another group size we can remove that group's private allocation.
    sizes_sorted = sorted(sizes)
    remaining = sum(sizes)
    best = (remaining, 0)
    for size in sizes_sorted:
        remaining -= size
        best = min(best, (case.pages * size + remaining, size))
    total, stride = best
    if total > BASE_PAGES * case.page_bytes:
        raise ValueError("long-stage queue exceeds staging byte budget")
    free = case.pages * stride
    offsets = []
    for size in sizes:
        if size > stride:
            offsets.append(free)
            free += size
        else:
            offsets.append(None)
    if free != total:
        raise ValueError("invalid staging byte count")
    return Layout(total, stride, tuple(offsets), shapes)
