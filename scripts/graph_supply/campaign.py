"""Bounded address space for disjoint windows of a 50M-table campaign.

The low half of the 32-bit space stays free for the companion schema draws.
Each window owns 42 numbers per table. Every slot starts with 16 attempts
plus one gap so categorical fractions rotate. The rest form a shared pool
of 16-attempt pages. Save grants before returning them. Replay consumes the
same grants, even if workers finish in another order. Exhaustion stops work.
"""

FIRST = 2**31
TABLES = 50_000_000
STRIDE = 42
ATTEMPTS = 16
PAGE_STRIDE = ATTEMPTS + 1
PAGES = 128
# A separate 1M rehearsal above the entire production range. Leave a gap
# to keep an overrun at the end of the production inventory invalid.
REHEARSAL = TABLES + 100_000
REHEARSAL_TABLES = 1_000_000


def start(table):
    if type(table) is not int or not 0 <= table <= TABLES:
        raise ValueError("outside campaign range")
    return FIRST + STRIDE * table


def window_start(first, count):
    """Keep both ranges disjoint even if a malformed window spans the gap."""
    if type(first) is not int or type(count) is not int or count < 1:
        raise ValueError("invalid campaign range")
    if first >= REHEARSAL and first + count <= REHEARSAL + REHEARSAL_TABLES:
        return FIRST + STRIDE * first
    start(first + count)
    return start(first)


def _end(offset, count):
    if type(offset) is not int or type(count) is not int or count <= 0:
        raise ValueError("invalid campaign range")
    first, gap = divmod(offset - FIRST, STRIDE)
    if first < 0 or gap or first % 200 or count % 200:
        raise ValueError("unaligned campaign range")
    return window_start(first, count) + STRIDE * count


def address(offset, count, slot, attempt, overflow):
    upper = _end(offset, count)
    if not 0 <= slot < count or not 0 <= attempt < PAGES * ATTEMPTS:
        raise ValueError("invalid campaign slot or attempt")
    page, index = divmod(attempt, ATTEMPTS)
    if not page:
        return offset + slot * PAGE_STRIDE + index
    if overflow is None:
        raise ValueError("missing campaign grant")
    first = overflow(slot, page)
    if (
        not offset + count * PAGE_STRIDE <= first <= upper - PAGE_STRIDE
        or (first - offset) % PAGE_STRIDE
    ):
        raise ValueError("out-of-range campaign grant")
    return first + index


class Ledger:
    """Single writer. A restored prefix can append new grants after restart."""

    def __init__(self, offset, count, emit, *, replay=()):
        self.limit = _end(offset, count)
        self.next = offset + count * PAGE_STRIDE
        self.count = count
        self.emit = emit
        self.pages = {}
        self.pending = []
        self.extend(replay)

    def extend(self, replay):
        """Validate new grants in allocation order independently of batch delivery order."""
        for rec in replay:
            key = rec["slot"], rec["page"]
            if type(rec["first"]) is not int or key in self.pages or self._new(*key) != rec:
                raise ValueError("invalid grant replay")
            self._store(rec)

    def _new(self, slot, page):
        if not (
            type(slot) is int and 0 <= slot < self.count and type(page) is int and 1 <= page < PAGES
        ):
            raise ValueError("invalid address page")
        if page > 1 and (slot, page - 1) not in self.pages:
            raise ValueError("missing preceding address page")
        if self.next + PAGE_STRIDE > self.limit:
            raise RuntimeError("exhausted campaign address pool")
        return dict(section="grant", slot=slot, page=page, first=self.next)

    def _store(self, rec):
        self.pages[rec["slot"], rec["page"]] = rec["first"]
        self.pending.append(dict(rec))
        self.next += PAGE_STRIDE

    def receipt(self, slots):
        """Send new allocations once, plus every page for the delivered slots."""
        issued, self.pending = self.pending, []
        return dict(issued=issued, grants=self.for_slots(slots))

    def last_page(self, slot):
        """Granted pages for each slot are contiguous and start after page zero."""
        page = 0
        while (slot, page + 1) in self.pages:
            page += 1
        return page

    def grant(self, slot, page):
        if (slot, page) not in self.pages:
            rec = self._new(slot, page)
            self.emit(rec)
            self._store(rec)
        return self.pages[slot, page]

    def for_slots(self, slots):
        """Snapshot grants used by these completed slots before recycling the page."""
        return [
            dict(section="grant", slot=s, page=p, first=self.pages[s, p])
            for s in slots
            for p in range(1, self.last_page(s) + 1)
        ]


def verify(case, grants, attempts):
    if case.offset < FIRST:
        if grants:
            raise ValueError("unexpected address grants")
        return None

    def missing(rec):
        raise ValueError("unrecorded address grant")

    ledger = Ledger(case.offset, case.count, missing, replay=grants)
    required = {(r["slot"], r["attempt"] // ATTEMPTS) for r in attempts if r["attempt"] >= ATTEMPTS}
    if set(ledger.pages) != required:
        raise ValueError("incomplete grant coverage")
    return ledger.grant


def request(pipe, slot, page):
    pipe.send(("grant", (slot, page)))
    return pipe.recv()
