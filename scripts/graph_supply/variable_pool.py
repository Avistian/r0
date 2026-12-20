"""Bounded shared pages for three training stages, with one writer per table."""

import mmap
import multiprocessing as mp
import os
import resource
import signal
import tempfile
import time
from collections import Counter, deque
from contextlib import contextmanager
from dataclasses import dataclass, replace
from functools import partial
from multiprocessing.connection import wait

import numpy as np
import torch

from . import (
    campaign,
    observation,
    plan,
    relay,
    reuse,
    speculative,
    step_schedule,
    strata,
    variable,
)
from .demand import context_size
from .measure import _memory
from .transport import Batch

# At the resident memory limit, n*b*(4*f+8) is bounded by the
# asymptote (70-0.38)*4/0.000017364, below 16 MiB including labels.
PAGE = 16 << 20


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
        return max(1, int((70.0 - 0.38) / (step_schedule.resident_gib(n, f, 1) - 0.38)))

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


def cases(phase):
    if phase == "linked":
        from . import campaign, gpu_budget

        cores = gpu_budget.resources(phase)["cpu"][1]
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


@contextmanager
def backing(case):
    limit = 96 if isinstance(case, Extended) and case.page_bytes == PAGE else 64
    if type(case.pages) is not int or not 2 <= case.pages <= limit:
        raise ValueError("invalid number of staging pages")
    with tempfile.TemporaryFile() as f:
        f.truncate(case.pages * case.page_bytes)
        yield f


class Pages:
    def __init__(self, case, fd):
        self.capacity = case.capacity
        self.page_bytes = case.page_bytes
        self.count = case.pages
        if os.fstat(fd).st_size != self.count * self.page_bytes:
            raise ValueError("incorrect staging file size")
        self.memory = mmap.mmap(fd, self.count * self.page_bytes)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.memory.close()

    def views(self, page, n, f, b, classes):
        if not 0 <= page < self.count:
            raise ValueError("invalid page")
        if not 1 <= b <= self.capacity(n, f) or b * n * (f * 4 + 8) > self.page_bytes:
            raise ValueError("group exceeds page capacity")
        prefix = context_size(n)
        pos = page * self.page_bytes
        dtype = np.int64 if classes else np.float32
        x = np.ndarray((b, n, f), np.float32, self.memory, pos)
        s = np.ndarray((b, prefix), dtype, self.memory, pos + x.nbytes)
        y = np.ndarray((b, n - prefix), dtype, self.memory, pos + x.nbytes + s.nbytes)
        return x, s, y

    def read(self, group, job):
        r = tuple(job["records"])
        if (
            tuple(item["slot"] for item in r) != group.slots
            or len({bool(item["classes"]) for item in r}) != 1
        ):
            raise ValueError("incorrect classes or slots in input batch")
        arrays = self.views(job["page"], group.rows, group.width, len(r), r[0]["classes"])
        return Batch(*arrays, r)

    def write(self, task, examples, records):
        bundle = task.bundle
        if tuple(r["slot"] for r in records) != bundle.slots:
            raise ValueError("incomplete proposal bundle")
        arrays = self.views(task.page, bundle.rows, bundle.width, task.size, records[0]["classes"])
        for pos, example in zip(task.indices, examples, strict=True):
            for dst, src in zip(
                arrays, (example.values, example.support, example.labels), strict=True
            ):
                if dst[pos].shape != src.shape or dst.dtype != src.dtype:
                    raise ValueError("invalid producer table layout")
                np.copyto(dst[pos], src, casting="no")


@dataclass(frozen=True)
class Task:
    gid: int
    page: int
    size: int
    indices: tuple[int, ...]
    bundle: variable.Group
    segment: int = 0


def _generate(pipe, case, task, pages, make):
    accepted = []

    def note(row):
        # Bound one proposal even if a slot needs several pages of refusals.
        # The supervisor still enforces the original whole-trial deadline.
        signal.alarm(case.timeout)
        pipe.send(("attempt", row))
        if row["status"] == "accepted":
            accepted.append(row)

    params = dict(count=case.count, offset=case.offset, emit=note)
    if make is variable.make:
        params["role"] = case.role
        if case.recipe == observation.RECIPE:
            params["observe"] = True
        params["overflow"] = partial(campaign.request, pipe)
    samples = make(task.bundle, **params)
    pages.write(task, samples, accepted)
    return _records(accepted, samples)


def _records(accepted, samples):
    return [
        dict(
            slot=r["slot"],
            classes=r["classes"],
            address=r["address"],
            location=x.location,
            scale=x.scale,
        )
        for r, x in zip(accepted, samples, strict=True)
    ]


def _worker(pipe, sources, fd, make):
    case = sources[0]
    signal.signal(signal.SIGALRM, signal.SIG_DFL)
    signal.signal(signal.SIGTERM, signal.SIG_DFL)
    with Pages(case, fd) as pages:
        limit = _memory()[0] + (case.memory << 20)
        resource.setrlimit(resource.RLIMIT_AS, (limit, limit))
        while (task := pipe.recv()) is not None:
            request = task.task if isinstance(task, speculative.Probe) else task
            case = sources[request.segment]
            signal.alarm(case.timeout)
            try:
                if isinstance(task, speculative.Probe):
                    record, example = task.execute(case, overflow=partial(campaign.request, pipe))
                    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                    pipe.send(("candidate", (record, example, peak)))
                    del example
                    continue
                result = _generate(pipe, case, task, pages, make)
            except Exception as exc:
                pipe.send(("failure", f"{type(exc).__name__} {exc}"[:480]))
                return
            finally:
                signal.alarm(0)
            pipe.send(("complete", (result, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)))


class Farm:
    """One bounded page per active group. Acknowledgment follows full H2D."""

    def __init__(
        self, case, fd, emit, *, make=variable.make, replay=(), strict_replay=False, series=None
    ):
        self.case = case
        self.fd = fd
        self.emit = emit

        self.series = relay.Series((case,)) if series is None else series
        if self.series.cases[0] != case:
            raise ValueError("unexpected first window")
        self.ledgers = self.series.ledgers(emit, replay, strict_replay)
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
        self.board = speculative.Board(case) if isinstance(case, Rolling) else None
        self.extra = Counter()
        self.outcomes = Counter()
        self.peak_kib = 0
        self.peak_ready_tables = 0
        self.peak_in_flight = 0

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
                p = ctx.Process(target=_worker, args=(child, self.series.cases, self.fd, self.make))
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
            pipe.send(ledger.grant(slot, page))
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
            raise RuntimeError(f"exhausted {search.limit} proposals for slot {record['slot']}")
        accepted = [search.results[search.first][1]]
        samples = [search.winner]
        with Pages(self.case, self.fd) as pages:
            pages.write(task, samples, accepted)
        self._save(task, _records(accepted, samples), peak)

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
        return dict(
            gid=gid,
            page=self.pages[gid],
            records=[self.records[gid][slot] for slot in self.groups[gid].slots],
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
