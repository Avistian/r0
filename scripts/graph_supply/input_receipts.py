"""Independently check the supervisor's proposals against the approved learner windows."""

from collections import Counter

from . import campaign, pinned


class Receipts:
    """One bounded ledger per active window. Check inputs before an optimizer can see them."""

    def __init__(self, series, replay=None):
        self.series = series
        self.replay = replay
        if replay is not None and getattr(replay, "sources", (replay.case,)) != series.cases:
            raise ValueError("wrong replay windows")
        self.approved = (
            series.ledgers(None, replay.grants, strict=True) if replay is not None else None
        )
        self.position = 0
        self.consumed = 0
        self.boundary = True
        self.seen = set()
        self.slots = set()
        self.states = None

    def _begin(self, index):
        case = self.series.cases[index]
        self.states = campaign.Ledger(case.offset, case.count, None)
        self.seen.clear()
        self.slots.clear()
        start = self.series.ends[index - 1] if index else 0
        self.remaining = Counter(
            bool(case.role(g.slots[0])[1])
            for g in self.series.groups[start : self.series.ends[index]]
        )

    def accept(self, source, batch, last):
        if (
            not isinstance(source, pinned.Prepared)
            or source.batch is not batch
            or not source.unchanged()
        ):
            raise ValueError("missing or unrelated campaign input receipt")
        series = self.series
        index = series.index(self.position)
        if self.boundary:
            self._begin(index)
        gid = source.gid
        if series.index(gid) != index or gid in self.seen:
            raise ValueError("repeated or misordered input receipt")
        group = series.groups[gid]
        case = series.cases[index]
        head = batch.classification
        if (
            gid >= self.position + case.pages
            or source.slots != group.slots
            or source.classes != tuple(case.role(s)[1] for s in group.slots)
            or tuple(batch.values.shape) != (len(group.slots), group.rows, group.width)
            or last != (self.remaining[head] == 1)
        ):
            raise ValueError("campaign receipt disagrees with group or accumulation boundary")
        if self.replay is None:
            if source.expected is not None:
                raise ValueError("missing independent expected replay receipt")
        elif (
            self.replay.order[self.position] != gid
            or source.sha256 != self.replay.expected(gid)
            or self.approved[index].receipt(())["issued"] != source.issued
        ):
            raise ValueError("changed replay receipt")
        if any(r["slot"] in self.slots for r in source.issued):
            raise ValueError("late grant after campaign slot delivery")
        self.states.extend(source.issued)
        if self.states.for_slots(group.slots) != source.grants:
            raise ValueError("campaign grant receipt mismatch")
        for slot, address in zip(group.slots, source.addresses, strict=True):
            first = case.offset + slot * campaign.PAGE_STRIDE
            starts = [
                first,
                *(self.states.pages[slot, p] for p in range(1, self.states.last_page(slot) + 1)),
            ]
            if type(address) is not int or not any(
                0 <= address - start < campaign.ATTEMPTS for start in starts
            ):
                raise ValueError("unapproved campaign proposal address")
        self.remaining[head] -= 1
        self.position += 1
        self.seen.add(gid)
        self.slots.update(group.slots)
        self.boundary = self.position == series.ends[index]
        if self.boundary:
            if len(self.slots) != case.count:
                raise ValueError("incomplete campaign receipt")
            self.consumed += case.count
        return source.event(series)
