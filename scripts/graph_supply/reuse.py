"""Bounded disjoint observations from a typed binary graph in its original worker."""

from contextlib import ExitStack

from . import graph, plan

VERSION = "graph-supply-stratified-4096-v3"
DRAWS = 4


class Producer:
    """Hold only the current fit, releasing it on a refusal or a different request."""

    def __init__(self):
        self.stack = ExitStack()
        self.request = self.emit = None
        self.part = 0

    def close(self):
        self.stack.close()
        self.request = self.emit = None
        self.part = 0

    def _sample(self, q, *, screen, inspect_target, stats):
        if self.request is None:
            self.request = q
            self.emit = self.stack.enter_context(graph.fitted(q, inspect_target=inspect_target))
        elif self.request != q:
            raise ValueError("schema changed on continuation")
        return self.emit(screen=screen, stats=stats)

    def __call__(self, job, *, width=512):
        if isinstance(job, plan.Sibling):
            if (
                self.request is None
                or self.request.seed != job.origin
                or job.part != self.part + 1
                or not 1 <= job.part < DRAWS
                or job.group != "typed"
                or job.classes != 2
                or job.address <= job.origin
            ):
                raise ValueError("invalid graph continuation")
            self.part = job.part
        else:
            self.close()
            if not isinstance(job, plan.Match):
                return plan.produce(job, width=width)
        example = None
        try:
            example, stats = plan.produce(job, sample=self._sample, width=width)
            return example, stats
        finally:
            if example is None or self.part == DRAWS - 1:
                self.close()


class Reservations:
    """Attach the next disjoint draw to a future typed slot with the same quota.

    Skip held slots when the normal issue cursor reaches them. A refused
    continuation restarts its slot on a new graph, just like a fresh refusal.
    """

    def __init__(self):
        self.held = set()

    def skip(self, cursor):
        while cursor in self.held:
            self.held.remove(cursor)
            cursor += 1
        return cursor

    def request(self, prior, schedule, cursor, total, limits):
        if not prior or "selected" not in prior or total is None or limits is None:
            return None
        part = prior.get("part", 0) + 1
        balance = prior["selected"]
        key = ("typed", 2, balance)
        if part >= DRAWS or not limits[key]:
            return None
        spare = cursor >= total
        end = cursor + 200 if spare else min(total, cursor + 200)
        for slot in range(cursor, end):
            if slot in self.held or schedule.role(slot) != key:
                continue
            if not spare:
                self.held.add(slot)
            job = schedule.issue(slot)
            # A fresh ordinary slot supplies its own matching credit.
            # Release it as usual if the new draw is rejected or rare.
            eligible = "either" if balance == "other" else "rare"
            return plan.Sibling(
                **vars(job),
                eligible=eligible,
                part=part,
                origin=prior.get("origin", prior["address"]),
            )
        return None
