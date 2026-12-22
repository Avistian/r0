"""Bounded shared pages for three training stages, with one writer per table."""

import multiprocessing as mp
import tempfile
import time
from collections import Counter, deque
from contextlib import contextmanager
from dataclasses import dataclass, replace
from functools import partial
from multiprocessing.connection import wait

import torch

from . import (
    campaign,
    distances,
    observation,
    plan,
    relay,
    reuse,
    speculative,
    staging,
    step_schedule,
    strata,
    support_screen,
    variable,
    variable_worker,
)
from .demand import context_size as context_size
from .transport import Batch as Batch
from .transport import Pages as Pages
from .variable_worker import Task as Task

# At the resident memory limit, n*b*(4*f+8) is bounded by the
# asymptote (70-0.38)*4/0.000017364, below 16 MiB including labels.
PAGE = 16 << 20
MEASURED_PAGE = 17 << 20


@dataclass(frozen=True)
class Case:
    workers: int
    count: int = 10000
    seed: int = 36741
    offset: int = 80_100_000
    pages: int = 32
    recipe: str = "L"
    memory: int = 1536
    timeout: int = 240
    shared: bool = False
    assigned: bool = False
    calibrated: bool = False

    page_bytes = PAGE
    stage = "A"
    role = staticmethod(strata.role)
    bundle_size = reuse.DRAWS

    def bundles(self, group):
        return variable.bundles(group, role=self.role, size=self.bundle_size)

    @property
    def capacity(self):
        return variable.calibrated_capacity if self.calibrated else variable.capacity

    def schedule(self, group):
        from . import law_sweep

        return law_sweep.schedule(group)

    def series(self):
        groups = variable.series(self.recipe, self.count, self.seed, calibrated=self.calibrated)
        return variable.assign(groups) if self.assigned else groups


@dataclass(frozen=True)
class Rolling(Case):
    """Fixed inventory, earliest ready group, parallel admission for hard slots."""

    calibrated: bool = True
    pages: int = 64
    lanes: int = 8
    prefill: int = 1200
    gp_lookahead = 0
    early_width = 0
    rare_width = 0

    def __post_init__(self):
        if not (1 <= self.lanes <= 16 and 1 <= self.prefill <= 10000):
            raise ValueError("invalid bounded queue")
        if not self.calibrated or self.assigned or self.shared:
            raise ValueError("rolling trials require independent specialist tasks")


@dataclass(frozen=True)
class Buffered(Rolling):
    """Dispatch potential exact-GP tasks early. Default to 1 GiB of staging pages."""

    gp_lookahead: int = 4


@dataclass(frozen=True)
class WideFirst(Buffered):
    """Prioritize expensive searches while keeping the original assignment."""

    gp_lookahead: int = 16
    early_width: int = 64
    rare_width: int = 96


@dataclass(frozen=True)
class Extended(WideFirst):
    bundle_size: int = 16


@dataclass(frozen=True)
class Screened(Extended):
    """Keep admission and packing unchanged, then check only the labeled prefix."""

    quality_version: str = support_screen.VERSION

    def __post_init__(self):
        super().__post_init__()
        if self.recipe != observation.RECIPE or self.quality_version != support_screen.VERSION:
            raise ValueError("invalid support screen")


@dataclass(frozen=True)
class Tall(Rolling):
    """Later stages use graph-only quotas even for draws below 4,096 rows."""

    cap: int = 25000
    pages: int = 16
    memory: int = 2220
    prefill: int = 96

    def __post_init__(self):
        super().__post_init__()
        if self.cap not in (25000, 60000):
            raise ValueError("invalid long stage")

    @property
    def stage(self):
        return "B" if self.cap == 25000 else "C"

    @property
    def page_bytes(self):
        return (104 if self.cap == 25000 else 240) << 20

    @property
    def role(self):
        return plan.Plan(self.cap, offset=0).role

    def capacity(self, n, f):
        if not 400 <= n <= self.cap:
            raise ValueError("outside long stage")
        chosen = step_schedule.select(n, f)
        if chosen.recompute:
            return chosen.batch
        return step_schedule.resident_capacity(n, f)

    def schedule(self, group):
        n, f, b = group.rows, group.width, len(group.slots)
        if not 1 <= b <= self.capacity(n, f):
            raise ValueError("long batch exceeds capacity")
        chosen = step_schedule.select(n, f)
        return replace(chosen, batch=b, row_tile=min(n * b, chosen.row_tile))

    def series(self):
        return variable.grouped(
            self.recipe, self.count, self.seed, self.cap, self.role, self.capacity
        )


@dataclass(frozen=True)
class BalancedTall(Tall):
    """Same graph-only plan with a required binary balance on each typed slot."""

    balance_version = "graph-supply-long-balance-v1"
    bundle_size = 1  # Retain exactly one fresh fit for each long-stage task.

    @property
    def role(self):
        first, gap = divmod(self.offset - campaign.FIRST, campaign.STRIDE)
        if (
            gap
            or first < 0
            or first % 200
            or not (
                first + self.count <= campaign.TABLES
                or first >= campaign.REHEARSAL
                and first + self.count <= campaign.REHEARSAL + campaign.REHEARSAL_TABLES
            )
        ):
            raise ValueError("balanced sources require an aligned campaign range")
        return partial(plan.balanced_role, first)


def _schedule(stage, cores):
    """Keep A under the report bound. Use the actual first two windows of B and C."""
    from itertools import islice

    from . import curriculum

    if stage == "A":
        windows = (
            curriculum.Window(i, "A", 250_000 + i * 10_000, 10_000, 36763 + i) for i in range(2)
        )
        workers, pages = cores - 3, 96
    else:
        layout = curriculum.Layout((49_057_200, 822_400, 120_400), seed=3670001)
        windows = islice((w for w in layout.windows() if w.stage == stage), 2)
        workers, pages = cores - 4, 48
    return tuple(
        replace(
            w.case(recipe=observation.RECIPE, screened=True, measured=True, balanced=True),
            workers=workers,
            pages=pages,
        )
        for w in windows
    )


def cases(phase):
    from . import gpu_budget

    if phase in gpu_budget.CHAINS:
        cores = gpu_budget.resources(phase)["cpu"][1]
        if phase in gpu_budget.SCHEDULE:
            return _schedule(phase[-1], cores)
        if phase == "masked":
            # Keep each 10k cycle whole within the 64 MiB receipt limit.
            return tuple(
                Extended(
                    cores - 3,
                    recipe=observation.RECIPE,
                    pages=96,
                    seed=36760 + i,
                    offset=campaign.start(220_000 + i * 10_000),
                )
                for i in range(3)
            )
        a = Extended(cores - 3, recipe="C128", seed=36750, offset=campaign.start(200_000))
        return a, replace(a, count=2000, seed=36751, offset=campaign.start(210_000))
    return (configuration(phase),)


def configuration(phase):
    from .gpu_budget import COMPACT_HOST, LONG, STREAM

    if phase in LONG:
        return Tall(**LONG[phase])

    if phase in STREAM:
        cpu, _, recipe, seed, offset = STREAM[phase]
        if phase in COMPACT_HOST:
            cls = Extended if recipe == "C1024" else WideFirst
            if phase == "ramC":
                cls = Buffered
            return cls(cpu - 3, recipe=recipe, seed=seed, offset=offset, count=40000)
        cfg = Rolling(cpu - 3, recipe=recipe, seed=seed, offset=offset)
        return replace(cfg, count=40000, pages=32) if phase in ("holdC", "holdC2") else cfg
    if phase == "packed24":
        return Case(21, calibrated=True, pages=64)
    return Case(
        {"variable16": 14, "variable24": 22, "variable32": 30, "shared24": 22}[phase],
        shared=phase == "shared24",
    )


def supports_pages(case, pages):
    """Unconditional depth limit. Deeper long queues require an exact chain."""
    limit = 96 if isinstance(case, Extended) and case.page_bytes in (PAGE, MEASURED_PAGE) else 64
    return type(pages) is int and 2 <= pages <= limit


def check_resources(case, spares=0, *, series=None):
    variable_worker.check_allocation(case, spares)
    if supports_pages(case, case.pages):
        return None
    if isinstance(case, Tall) and type(case.pages) is int and case.pages > 64:
        return staging.layout(case, series)
    raise ValueError("invalid number of staging pages")


@contextmanager
def backing(case, *, series=None):
    layout = check_resources(case, series=series)
    with tempfile.TemporaryFile() as f:
        f.truncate(layout.size if layout else case.pages * case.page_bytes)
        yield f


class Farm:
    """One bounded page per active group. Acknowledgment follows full H2D."""

    def __init__(
        self,
        case,
        fd,
        emit,
        *,
        make=variable.make,
        replay=(),
        strict_replay=False,
        series=None,
        spares=0,
    ):
        check_resources(case, spares, series=series)
        if spares and not isinstance(case, Tall):
            raise ValueError("spare cores are reserved for long-stage distances")
        self.team = distances.Team(case.workers, spares) if spares else None
        self.case = case
        self.fd = fd
        self.emit = emit

        self.series = relay.Series((case,)) if series is None else series
        if self.series.cases[0] != case:
            raise ValueError("unexpected first window")
        replay = tuple(replay)
        self.ledgers = self.series.ledgers(emit, replay, strict_replay)
        if strict_replay:
            for grant in replay:
                emit(dict(grant))
        self.make = make
        self.groups = self.series.groups
        self.pages = {}
        self.records = {}
        self.queue = deque()
        self.ready = deque()
        self.next = 0
        self.active = None
        self.workers = {}
        self.busy = {}
        self.board = (
            speculative.Board(case, replay_ledgers=self.ledgers if strict_replay else ())
            if isinstance(case, Rolling)
            else None
        )
        self.extra = Counter()
        self.outcomes = Counter()
        self.peak_kib = 0
        self.peak_ready_tables = 0
        self.peak_in_flight = 0

    def assistance(self):
        return self.team.report() if self.team is not None else {}

    def _open(self, page):
        if self.next == len(self.groups):
            return
        gid = self.next
        self.next += 1
        self.pages[gid] = page
        self.peak_in_flight = max(
            self.peak_in_flight, sum(len(self.groups[i].slots) for i in self.pages)
        )
        self.records[gid] = {}
        group = self.groups[gid]
        pos = {s: i for i, s in enumerate(group.slots)}
        index = self.series.index(gid)
        source = self.series.cases[index]
        role = source.role
        for b in sorted(
            source.bundles(group),
            key=lambda job: speculative.scheduling_weight(job, role),
            reverse=True,
        ):
            task = Task(gid, page, len(pos), tuple(pos[s] for s in b.slots), b, index)
            if self.board is not None and self.case.stage == "A" and self.board.add(task):
                continue
            if self.board and self.board.early(b, source):
                self.queue.appendleft(task)
            else:
                self.queue.append(task)

    def _ahead(self):
        # Admission can take hundreds of proposals for a short multiclass table.
        # Bring its work forward only. Head, position and candidate order stay put.
        def first(task):
            g = task.bundle
            name, k, _ = strata.role(g.slots[0])
            return name == "equal" and k > 2 and (g.rows < k * 22 or g.rows < 2 * g.width)

        # Never delay the first two cold groups to make timed work look faster.
        self.queue = deque(sorted(self.queue, key=lambda t: (t.gid >= 2, not first(t), t.gid)))

    def _start(self, pipe):
        if self.board is None:
            task = self.queue.popleft() if self.queue else None
        else:
            task = self.board.take(self.queue)
        if task is not None:
            self.busy[pipe] = task
            pipe.send(task)

    def _wake(self):
        for pipe in self.workers:
            if pipe not in self.busy:
                self._start(pipe)

    def __enter__(self):
        if torch.cuda.is_initialized() or torch.get_num_threads() != 1:
            raise RuntimeError("single-threaded CPU supervisor required")
        ctx = mp.get_context("fork")
        try:
            for page in range(self.case.pages):
                self._open(page)
            if self.board and self.case.recipe == observation.RECIPE:
                end = min(self.next, self.series.ends[0])
                counts = (len(g.slots) for g in self.groups[:end])
                speculative.prime(self.queue, counts, self.case.prefill)
            elif self.case.calibrated and not self.board:
                self._ahead()
            for i in range(self.case.workers):
                parent, child = ctx.Pipe()
                p = ctx.Process(
                    target=variable_worker.run,
                    args=(child, self.series, self.fd, self.make, self.team, i),
                )
                p.start()
                child.close()
                self.workers[parent] = (i, p)
                self._start(parent)
            return self
        except BaseException:
            self.close()
            raise

    def __exit__(self, *args):
        self.close()

    def close(self):
        for pipe, (_, p) in self.workers.items():
            pipe.close()
            if p.is_alive():
                p.kill()
            p.join()
            p.close()
        self.workers.clear()
        if self.board:
            for task, search in self.board.open.items():
                for i, row in search.results.values():
                    self.emit(dict(section="pending-attempt", gid=task.gid, worker=i, **row))

    def _receive(self, pipe):
        i, p = self.workers[pipe]
        message = self.busy[pipe]
        candidate = isinstance(message, speculative.Probe)
        task = message.task if candidate else message
        try:
            event, row = pipe.recv()
        except (ConnectionError, EOFError):
            p.join(1)
            event, row = "failure", f"worker exit {p.exitcode}"
        if event == "grant":
            slot, page = row
            ledger = self.ledgers[task.segment]
            if (
                ledger is None
                or slot not in task.bundle.slots
                or (candidate and page != message.attempt // campaign.ATTEMPTS)
            ):
                raise ValueError("unassigned address page")
            grant = ledger.grant(slot, page)
            if (
                page == 1
                and not candidate
                and slot != task.bundle.slots[-1]
                and variable_worker.split_enabled(self.series.cases[task.segment], self.make)
            ):
                # Every overflow address exceeds every slot's initial address.
                # A draw here cannot parent the next slot, even on success.
                end = task.bundle.slots.index(slot) + 1
                self.busy[pipe] = task.portion(0, end)
                self.queue.appendleft(task.portion(end))
                self._wake()
            pipe.send(grant)
            return
        if event == "candidate" and candidate:
            del self.busy[pipe]
            self._candidate(message, i, *row)
            self._wake()
            return
        if event == "attempt" and not candidate:
            if row["slot"] not in task.bundle.slots:
                raise ValueError("unassigned proposal")
            self.emit(dict(section="attempt", gid=task.gid, worker=i, **row))
            self.outcomes[row["status"]] += 1
            return
        if event != "complete" or candidate:
            self.emit(
                dict(section="failure", worker=i, gid=task.gid, slots=task.bundle.slots, reason=row)
            )
            raise RuntimeError(row)
        del self.busy[pipe]
        self._save(task, *row)
        self._start(pipe)

    def _candidate(self, probe, worker, record, example, peak):
        self.peak_kib = max(peak, self.peak_kib)
        search = self.board.accept(probe, worker, record, example)
        if search is None:
            return
        task = probe.task
        for section, i, r in search.outcomes():
            self.emit(dict(section=section, gid=task.gid, worker=i, **r))
            counts = self.outcomes if section == "attempt" else self.extra
            counts[r["status"]] += 1
        if search.winner is None:
            if search.limit < variable.LIMIT:
                raise ValueError(f"unrecorded input replay grant for slot {record['slot']}")
            raise RuntimeError(f"exhausted {search.limit} proposals for slot {record['slot']}")
        accepted = [search.results[search.first][1]]
        samples = [search.winner]
        with Pages(self.case, self.fd, series=self.series) as pages:
            pages.write(task, samples, accepted)
        self._save(task, variable_worker.records(accepted, samples), peak)

    def _save(self, task, records, peak):
        self.peak_kib = max(peak, self.peak_kib)
        if tuple(r["slot"] for r in records) != task.bundle.slots:
            raise ValueError("mismatched table replies")
        saved = self.records[task.gid]
        for r in records:
            if r["slot"] in saved:
                raise ValueError("duplicate table")
            saved[r["slot"]] = r
        if len(saved) == task.size:
            self.ready.append(task.gid)
            self.peak_ready_tables = max(
                self.peak_ready_tables, sum(len(self.groups[i].slots) for i in self.ready)
            )

    def poll(self, deadline, learner=None):
        channels = list(self.busy)
        if learner is not None:
            channels.append(learner)
        if not channels:
            raise ValueError("no tasks outstanding")
        replies = wait(channels, timeout=max(0, deadline - time.monotonic()))
        if not replies or time.monotonic() >= deadline:
            raise TimeoutError("variable trial deadline")
        for pipe in replies:
            if pipe is not learner:
                self._receive(pipe)
        return learner in replies

    def take(self, *, gid=None):
        if self.active is not None:
            raise ValueError("unacknowledged input")
        if gid is None:
            gid = self.ready.popleft()
        else:
            self.ready.remove(gid)
        self.active = gid
        ledger = self.ledgers[self.series.index(gid)]
        slots = self.groups[gid].slots
        return dict(
            gid=gid,
            page=self.pages[gid],
            records=[self.records[gid][slot] for slot in slots],
            **(ledger.receipt(slots) if ledger and ledger.pages else {}),
        )

    def release(self, gid):
        if self.active != gid:
            raise ValueError("unexpected page acknowledgment")
        self.active = None
        del self.records[gid]
        self._open(self.pages.pop(gid))
        if self.case.calibrated and self.queue and not self.board:
            self._ahead()
        if self.queue or self.board:
            self._wake()

    def complete(self):
        if (
            self.next != len(self.groups)
            or self.pages
            or self.busy
            or self.queue
            or (self.board and (self.board.open or self.board.active))
            or self.outcomes["accepted"] != self.series.total
        ):
            raise ValueError("incomplete variable inventory")
