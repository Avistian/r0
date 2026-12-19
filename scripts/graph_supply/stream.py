"""Supervised CPU producers with one outstanding proposal per worker."""

import multiprocessing as mp
import resource
import signal
import time
from collections import Counter
from dataclasses import asdict
from multiprocessing.connection import wait

import numpy as np
import torch

from .demand import tables_per_second
from .measure import _memory
from .plan import Plan, produce
from .transport import Slots


def _worker(conn, slots, i, timeout, memory):
    """Parent owns every address. A closed pipe never acknowledges a partial slot."""
    signal.signal(signal.SIGALRM, signal.SIG_DFL)
    signal.signal(signal.SIGTERM, signal.SIG_DFL)
    if memory:
        ceiling = _memory()[0] + memory * 2**20
        resource.setrlimit(resource.RLIMIT_AS, (ceiling, ceiling))
    while True:
        job = conn.recv()
        if job is None:
            return
        signal.alarm(timeout)
        start = time.monotonic()
        try:
            example, stats = produce(job)
            if example is not None:
                slots.write(i, example, job.classes)
                stats.update(location=example.location, scale=example.scale)
                del example
        except Exception as exc:
            capacity = isinstance(
                exc, MemoryError
            ) or "DefaultCPUAllocator: not enough memory" in str(exc)
            stats = dict(
                **asdict(job),
                status="memory" if capacity else "error",
                reason=f"{type(exc).__name__} {exc}"[:480],
            )
        signal.alarm(0)
        stats.update(
            worker_wall=time.monotonic() - start,
            peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        )
        conn.send(stats)
        if stats["status"] in ("error", "memory"):
            return


class Live:
    """One bounded pool for one shape. Each failed slot keeps its task and source role."""

    def __init__(self, rows, *, workers, offset, emit, proposal_timeout=300, memory=0):
        if not 1 <= workers <= 63 or not 1 <= proposal_timeout <= 900 or memory < 0:
            raise ValueError("invalid CPU pool limits")
        self.plan = Plan(rows, offset=offset)
        self.rows = rows
        self.workers = workers
        self.timeout = proposal_timeout
        self.memory = memory
        self.emit = emit
        self.next_slot = 0
        self.procs = {}
        self.conns = {}
        self.busy = {}
        self.ready = {}
        self.outcomes = Counter()
        self.slots = None

    def _spawn(self, i):
        ctx = mp.get_context("fork")
        parent, child = ctx.Pipe()
        proc = ctx.Process(
            target=_worker, args=(child, self.slots, i, self.timeout, self.memory), daemon=True
        )
        try:
            proc.start()
        except BaseException:
            parent.close()
            raise
        finally:
            child.close()
        self.procs[i] = proc
        self.conns[i] = parent

    def _stop(self, i):
        self.conns.pop(i).close()
        p = self.procs.pop(i)
        if p.is_alive():
            p.kill()
        p.join()
        code = p.exitcode
        p.close()
        return code

    def _start(self, i, slot=None):
        if slot is None:
            slot = self.next_slot
            self.next_slot += 1
        job = self.plan.issue(slot)
        self.busy[i] = job, time.monotonic()
        self.conns[i].send(job)

    def __enter__(self):
        if self.slots is not None or torch.get_num_threads() != 1:
            raise RuntimeError("live generator requires single-threaded CPU workers")
        self.slots = Slots(self.workers, self.rows, 512)
        try:
            for i in range(self.workers):
                self._spawn(i)
                self._start(i)
            return self
        except BaseException:
            self.close()
            raise

    def __exit__(self, *args):
        self.close()

    def close(self):
        for i in list(self.procs):
            self._stop(i)
        if self.slots is not None:
            self.slots.close()
            self.slots = None
        for job, t in self.busy.values():
            self.emit(dict(section="pending", **asdict(job), age=time.monotonic() - t))
        self.busy.clear()
        for stats in self.ready.values():
            self.emit(
                dict(section="unused", rows=self.rows, slot=stats["slot"], address=stats["address"])
            )
        self.ready.clear()

    def _finish(self, i):
        job, t = self.busy.pop(i)
        try:
            row = self.conns[i].recv()
        except (EOFError, ConnectionError):
            p = self.procs[i]
            p.join(2)
            code = self._stop(i)
            reason = "timeout" if code == -signal.SIGALRM else "crash"
            row = dict(
                **asdict(job),
                status=reason,
                reason=f"worker exit {code}",
                worker_wall=time.monotonic() - t,
            )
        if any(row[k] != v for k, v in asdict(job).items()):
            raise ValueError("mismatched worker reply")
        status = row["status"]
        self.outcomes[status] += 1
        self.emit(dict(section="attempt", worker=i, **row))
        if status == "accepted":
            self.ready[i] = row
        else:
            if status in ("memory", "error"):
                self._stop(i)
            if i not in self.procs:
                self._spawn(i)
            self._start(i, job.slot)

    def _pump(self, end, limit=None):
        # If all workers have completed, keep each output in its own slot until
        # the caller has copied it. No archive, replay buffer, or unbounded queue.
        remaining = end - time.monotonic()
        if remaining <= 0:
            return
        if not self.busy:
            time.sleep(remaining)
            return
        channels = {self.conns[i]: i for i in self.busy}
        for conn in wait(list(channels), timeout=remaining):
            self._finish(channels[conn])
            if limit is not None and len(self.ready) >= limit:
                return

    def _choose(self, size, limits):
        buckets = {True: [], False: []}
        quota = {True: Counter(), False: Counter()}
        for i, r in self.ready.items():
            task = bool(r["classes"])
            kind = r["group"] == "equal"
            if limits is not None and quota[task][kind] >= limits[kind]:
                continue
            quota[task][kind] += 1
            buckets[task].append(i)
            if len(buckets[task]) == size:
                return buckets[task]
        return []

    def prime(self, size, *, timeout):
        """Cold fill, timed separately. Start as soon as one compatible batch exists."""
        if not 1 <= size <= (self.workers + 1) // 2:
            raise ValueError("need enough workers for two task buckets")
        start = time.monotonic()
        while not self._choose(size, None):
            if time.monotonic() - start >= timeout:
                raise TimeoutError("cold fill timed out")
            self._pump(start + timeout, 2 * size)
        return time.monotonic() - start

    def batch(self, size, *, timeout, limits=None):
        end = time.monotonic() + timeout
        while not (indices := self._choose(size, limits)):
            if time.monotonic() >= end or not self.busy:
                raise TimeoutError("no compatible batch before input deadline")
            self._pump(end)
        records = [self.ready.pop(i) for i in indices]
        batch = self.slots.read(indices, records)
        for i in indices:
            self._start(i)
        return batch

    def until(self, deadline):
        while time.monotonic() < deadline:
            self._pump(deadline)


def clock(live, *, batch_size, count, mfu, timeout, exact=False):
    """CPU demand clock. Charge every nanosecond outside nominal compute to input wait."""
    if count < 1 or batch_size < 1 or count % batch_size or (exact and count % 200):
        raise ValueError("incomplete measurement block")
    rate = tables_per_second(live.rows, 512, mfu)
    pause = batch_size / rate
    target = count * 13 // 200 if live.rows == 4096 else 0
    limits = {True: target, False: count - target} if exact else None
    groups = Counter()
    waits = []
    given = 0
    before = live.outcomes.copy()
    initial = len(live.ready)
    status = "complete"
    start = last = prior = time.monotonic()

    def summary(now):
        elapsed = now - start
        nominal = given / rate
        return dict(
            rows=live.rows,
            batch_size=batch_size,
            mfu=mfu,
            rate=rate,
            requested=count,
            count=given,
            elapsed=elapsed,
            nominal_s=nominal,
            wait_s=elapsed - nominal,
            wait_fraction=(elapsed - nominal) / elapsed,
            groups=dict(groups),
            ready_start=initial,
            ready_end=len(live.ready),
            outcomes=dict(live.outcomes - before),
        )

    for _ in range(count // batch_size):
        remaining = timeout - (time.monotonic() - start)
        if remaining < pause:
            status = "deadline"
            break
        try:
            data = live.batch(batch_size, timeout=remaining - pause, limits=limits)
        except TimeoutError:
            status = "starved"
            break
        supplied = time.monotonic()
        waits.append(supplied - prior)
        for row in data.records:
            groups[row["group"]] += 1
            if limits is not None:
                limits[row["group"] == "equal"] -= 1
        given += batch_size
        live.emit(
            dict(
                section="batch",
                rows=live.rows,
                mfu=mfu,
                number=given // batch_size,
                slots=[r["slot"] for r in data.records],
                wait=waits[-1],
                time=supplied - start,
            )
        )
        live.until(supplied + pause)
        del data
        prior = supplied + pause
        now = time.monotonic()
        if now - last >= 15:
            r = summary(now)
            print(
                f"stage=delivery rows={live.rows} mfu={mfu} tables={given}/{count} "
                f"wait={r['wait_fraction']:.4f} ready={len(live.ready)} outcomes={r['outcomes']}",
                flush=True,
            )
            last = now
    result = summary(time.monotonic())
    result.update(
        section="delivery",
        status=status,
        peak_wait=max(waits, default=None),
        p95_wait=float(np.quantile(waits, 0.95)) if waits else None,
        passed=status == "complete"
        and result["wait_fraction"] < 0.05
        and not any(result["outcomes"].get(k) for k in ("error", "crash")),
    )
    live.emit(result)
    return result
