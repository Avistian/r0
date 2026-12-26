"""Run consecutive same-stage windows with one set of workers and staging pages."""

from bisect import bisect_right
from dataclasses import replace
from functools import partial

from . import campaign


class Series:
    """Group IDs span the chain. Slot IDs, attempts and grants are window-local.

    Only *preparation* may cross a boundary. The last optimizer step for
    each specialist finishes before any subsequent window is consumed.
    """

    def __init__(self, cases):
        if not cases:
            raise ValueError("empty series")
        self.cases = tuple(cases)
        first = self.cases[0]
        self.groups = []
        self.ends = []
        self.total = 0
        seeds = set()
        for case in self.cases:
            if len(cases) > 1 and (
                first.offset < campaign.FIRST
                or not getattr(first, "lanes", 0)
                or case.seed in seeds
                or case.offset != first.offset + self.total * campaign.STRIDE
                or case != replace(first, count=case.count, offset=case.offset, seed=case.seed)
            ):
                raise ValueError("incompatible generation windows")
            seeds.add(case.seed)
            self.groups.extend(case.series())
            self.total += case.count
            self.ends.append(len(self.groups))

    def index(self, gid):
        if type(gid) is not int or not 0 <= gid < len(self.groups):
            raise ValueError("invalid series group")
        return bisect_right(self.ends, gid)

    def pick(self, position, ready):
        """A prefetched future window must wait even if a current group stalls."""
        if position == len(self.groups):
            return None
        index = self.index(position)
        gid = min(ready, default=None)
        return gid if gid is not None and self.index(gid) == index else None

    def ledgers(self, emit, replay, strict):
        def record(index, r):
            if strict:
                raise ValueError(f"unrecorded input replay grant for slot {r['slot']}")
            emit(r if len(self.cases) == 1 else dict(r, segment=index))

        grouped = [[] for _ in self.cases]
        for r in replay:
            entry = dict(r)
            index = entry.pop("segment", 0 if len(self.cases) == 1 else None)
            if type(index) is not int or not 0 <= index < len(self.cases):
                raise ValueError("invalid grant segment")
            grouped[index].append(entry)
        result = []
        for i, case in enumerate(self.cases):
            if case.offset < campaign.FIRST:
                if grouped[i]:
                    raise ValueError("unexpected grant replay")
                result.append(None)
            else:
                result.append(
                    campaign.Ledger(case.offset, case.count, partial(record, i), replay=grouped[i])
                )
        return result

    def replay(self, events):
        return Replay(self, events)


class Replay:
    """A chain can be split back into independently replayable windows."""

    def __init__(self, series, events):
        from .input_replay import Schedule

        self.case = series.cases[0]
        self.sources = series.cases
        self.grants = []
        self.order = []
        self.digests = {}
        self.selections = {}
        self.table_losses = {}
        self.qk_guards = {}
        pieces = [[] for _ in self.sources]
        for r in events:
            if r["section"] == "grant":
                self.grants.append(dict(r))
                item = dict(r)
                index = item.pop("segment", 0 if len(pieces) == 1 else None)
                if type(index) is not int or not 0 <= index < len(pieces):
                    raise ValueError("invalid replay segment")
                pieces[index].append(item)
            if r["section"] != "update":
                continue
            gid = r["gid"]
            index = series.index(gid)
            if index != series.index(len(self.order)):
                raise ValueError("update crossed a window boundary")
            self.order.append(gid)
            self.digests[gid] = r["input_sha256"]
            if "selection" in r:
                self.selections[gid] = r["selection"]
            if "table_loss" in r:
                self.table_losses[gid] = r["table_loss"]
            if "qk_guard" in r:
                self.qk_guards[gid] = r["qk_guard"]
            base = series.ends[index - 1] if index else 0
            pieces[index].append(dict(r, gid=gid - base))
        self.windows = tuple(
            Schedule(c, part) for c, part in zip(self.sources, pieces, strict=True)
        )
        self.order = tuple(self.order)
        self.grants = tuple(self.grants)

    def expected(self, gid):
        return self.digests[gid]
