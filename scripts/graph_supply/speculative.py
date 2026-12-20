"""Bounded parallel search for long, independent Equal-weight refusal sequences."""

from dataclasses import dataclass

from . import campaign, plan, strata, variable


def scheduling_weight(bundle, role):
    # Start expensive roles first within a page. Every slot must complete.
    kind, _, balance = role(bundle.slots[0])
    return (
        {"equal": 5, "typed": 2}.get(kind, 1) * len(bundle.slots) * (2 if balance == "rare" else 1)
    )


def prime(queue, counts, target):
    """Move a bounded initial prefix ahead of early searches on later pages.

    Work already assigned to parallel search stays there. All other tasks
    keep their original order within either side of the partition.
    """
    if not target:
        return
    total = 0
    boundary = 0
    for n in counts:
        total += n
        boundary += 1
        if total >= target:
            break
    ordered = sorted(queue, key=lambda t: t.gid >= boundary)
    queue.clear()
    queue.extend(ordered)


def difficult(bundle):
    name, k, _ = strata.role(bundle.slots[0])
    return (
        len(bundle.slots) == 1
        and name == "equal"
        and k > 2
        and (bundle.rows < k * 32 or bundle.rows < 2 * bundle.width)
    )


@dataclass(frozen=True)
class Probe:
    task: object
    attempt: int

    def execute(self, case, *, overflow=None):
        group = self.task.bundle
        (slot,) = group.slots
        job = variable.issue(
            slot, group.rows, case.count, case.offset, self.attempt, None, overflow=overflow
        )
        if job.group != "equal":
            raise ValueError("parallel trials require independent Equal-weight addresses")
        if hasattr(case, "quality_version"):
            data, row = plan.produce(job, width=group.width, screened=True)
        else:
            data, row = plan.produce(job, width=group.width)
        return dict(attempt=self.attempt, **row), data


class Search:
    """Only the earliest accepted proposal owns the slot. Never drop later outcomes."""

    def __init__(self, task, *, lanes, serial=4, limit=variable.LIMIT, minimum=0):
        if (
            not 1 <= lanes <= 16
            or not 0 <= serial < limit <= variable.LIMIT
            or not 0 <= minimum <= limit
        ):
            raise ValueError("invalid bounded search")
        self.task = task
        self.lanes = lanes
        self.serial = serial
        self.minimum = minimum
        self.limit = limit
        self.next = 0
        self.pending = set()
        self.results = {}
        self.first = limit
        self.winner = None

    @property
    def available(self):
        concurrency = 1 if len(self.results) < self.serial else self.lanes
        return self.next < max(self.first, self.minimum) and len(self.pending) < concurrency

    @property
    def done(self):
        return not self.pending and not self.available

    def start(self):
        if not self.available:
            raise ValueError("no available proposal")
        attempt = self.next
        self.pending.add(attempt)
        self.next += 1
        return attempt

    def finish(self, worker, row, example):
        n = row["attempt"]
        if n not in self.pending:
            raise ValueError("unassigned result")
        if row["status"] == "refused":
            if example is not None or not row.get("reason"):
                raise ValueError("missing refusal or incorrect payload")
        elif row["status"] == "accepted" and example is not None:
            if n < self.first:
                self.first = n
                self.winner = example
        else:
            raise ValueError("invalid search reply")
        self.pending.remove(n)
        self.results[n] = (worker, row)

    def outcomes(self):
        if not self.done:
            raise ValueError("incomplete search")
        for i in range(self.next):
            worker, row = self.results[i]
            yield "attempt" if i <= self.first else "extra-attempt", worker, row


class Board:
    """Spend a bounded fraction of the existing workers on predicted stragglers."""

    def __init__(self, case, *, replay_ledgers=()):
        self.replay_ledgers = replay_ledgers
        self.open = {}
        self.case = case
        self.workers = case.workers
        self.lanes = case.lanes
        self.active = 0

    def early(self, bundle, source=None):
        """Only inspect the planned role, shape and preassigned family names."""
        from . import campaign, equal

        source = self.case if source is None else source
        lookahead = source.gp_lookahead
        if not lookahead and not source.rare_width:
            return False
        # A slot can have different balance requirements in adjacent windows.
        name, _, balance = source.role(bundle.slots[0])
        if name != "equal":
            return balance == "rare" and 0 < source.rare_width <= bundle.width
        if 0 < source.early_width <= bundle.width:
            return True
        if bundle.rows > 1024:
            return False
        (slot,) = bundle.slots
        for i in range(lookahead):
            address = campaign.address(source.offset, source.count, slot, i, None)
            if equal.CONTROL.proposal(address).family == "analytic/gp":
                return True
        return False

    def add(self, task):
        if not difficult(task.bundle):
            return False
        ledger = self.replay_ledgers[task.segment] if self.replay_ledgers else None
        minimum, limit = 0, variable.LIMIT
        if ledger is not None:
            # The worker that found a winning index may answer earlier or later
            # this time. Touch every recorded page, including a speculative one,
            # without demanding a new page while the winner is still running.
            page = ledger.last_page(task.bundle.slots[0])
            minimum = page * campaign.ATTEMPTS + 1
            limit = (page + 1) * campaign.ATTEMPTS
        self.open[task] = Search(task, lanes=self.lanes, minimum=minimum, limit=limit)
        return True

    def take(self, queue):
        if self.open and (not queue or self.active < max(1, self.workers // 3)):
            available = (s for s in self.open.values() if s.available)
            search = min(available, key=lambda s: (len(s.pending), s.task.gid), default=None)
            if search is not None:
                self.active += 1
                return Probe(search.task, search.start())
        return queue.popleft() if queue else None

    def accept(self, probe, worker, row, example):
        search = self.open[probe.task]
        if probe.attempt != row["attempt"] or (row["slot"],) != probe.task.bundle.slots:
            raise ValueError("unexpected proposal result")
        search.finish(worker, row, example)
        self.active -= 1
        return self.open.pop(probe.task) if search.done else None
