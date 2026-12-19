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

from . import equal, proposal_profile, reuse, strata
from .demand import tables_per_second
from .measure import _memory
from .plan import Binary, Match, Plan, Sibling, _block, produce
from .transport import Slots


def _worker(conn, slots, timeout, memory, diagnostics, repeat):
    """Parent owns every address. A closed pipe never acknowledges a partial slot."""
    signal.signal(signal.SIGALRM, signal.SIG_DFL)
    signal.signal(signal.SIGTERM, signal.SIG_DFL)
    if memory:
        ceiling = _memory()[0] + memory * 2**20
        resource.setrlimit(resource.RLIMIT_AS, (ceiling, ceiling))
    draw = reuse.Producer() if repeat else produce
    while True:
        job = conn.recv()
        if job is None:
            return
        signal.alarm(timeout)
        start = time.monotonic()
        example = None
        try:
            if diagnostics and proposal_profile.selected(job):
                example, stats = proposal_profile.run(draw, job)
            else:
                example, stats = draw(job)
            if example is not None:
                stats.update(location=example.location, scale=example.scale)
        except Exception as exc:
            capacity = isinstance(exc, MemoryError) or (
                "DefaultCPUAllocator" in str(exc)
                and ("allocate memory" in str(exc) or "not enough memory" in str(exc))
            )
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
        if example is not None:
            grant = conn.recv()
            if grant is None:
                return
            bank, offset, address = grant
            if address != job.address:
                raise ValueError("stale worker grant")
            slots.write(bank, offset, example, job.classes)
            del example
            conn.send(grant)


class Live:
    """One bounded pool for one shape. Each failed slot keeps its task and source role."""

    def __init__(
        self,
        rows,
        *,
        workers,
        offset,
        emit,
        proposal_timeout=300,
        memory=0,
        batch_size=None,
        fd=None,
        stratified=False,
        matching=False,
        repeat=False,
        diagnostics=False,
    ):
        if not 1 <= workers <= 63 or not 1 <= proposal_timeout <= 900 or memory < 0:
            raise ValueError("invalid CPU pool limits")
        if type(matching) is not bool or matching and not stratified:
            raise ValueError("binary matching requires a stratified schedule")
        if type(repeat) is not bool or repeat and not matching:
            raise ValueError("graph reuse requires binary matching")
        self.reservations = reuse.Reservations() if repeat else None
        self.matching = strata.Matching() if matching else None
        self.plan = Plan(rows, offset=offset, stratified=stratified)
        self.rows = rows
        self.workers = workers
        self.timeout = proposal_timeout
        self.memory = memory
        self.fd = fd
        self.emit = emit
        self.diagnostics = diagnostics
        self.next_slot = 0
        self.total = self.limits = None
        self.capacity = min(4, (workers + 1) // 2) if batch_size is None else batch_size
        if not 1 <= self.capacity <= (workers + 1) // 2:
            raise ValueError("invalid staging capacity")
        self.procs = {}
        self.conns = {}
        self.busy = {}
        self.ready = {}
        self.peak_ready = 0
        self.outcomes = Counter()
        self.slots = None
        self.copy_s = 0.0
        self.block_s = 0.0

    def _spawn(self, i):
        ctx = mp.get_context("fork")
        parent, child = ctx.Pipe()
        proc = ctx.Process(
            target=_worker,
            args=(
                child,
                self.slots,
                self.timeout,
                self.memory,
                self.diagnostics,
                self.reservations is not None,
            ),
            daemon=True,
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

    def _key(self, record):
        balance = record.get("balance")
        if record.get("status") == "accepted" and "eligible" in record:
            balance = record["selected"]
        return self.plan.key(record["group"], record["classes"], balance)

    def _issue(self):
        if self.reservations:
            self.next_slot = self.reservations.skip(self.next_slot)
        if self.limits is not None and self.next_slot >= self.total:
            # Once the full schedule is in flight, request additional fresh
            # proposals only for source/task quotas still outstanding.
            if not any(self.limits.values()):
                return None
            outstanding = Counter(self._key(vars(q)) for q, _ in self.busy.values())
            outstanding.update(self._key(r) for r in self.ready.values())
            needed = min(
                (k for k, v in self.limits.items() if v),
                key=lambda k: outstanding[k] - self.limits[k],
            )
            while True:
                if self.plan.key(*self.plan.role(self.next_slot)) == needed:
                    break
                self.next_slot += 1
        job = self.plan.issue(self.next_slot)
        self.next_slot += 1
        return job

    def _start(self, i, slot=None, prior=None):
        job = None
        if self.reservations and prior:
            job = self.reservations.request(
                prior, self.plan, self.next_slot, self.total, self.limits
            )
        if job is None:
            job = self._issue() if slot is None else self.plan.issue(slot)
        if job is None:
            return
        if self.matching and isinstance(job, Binary) and not isinstance(job, Sibling):
            eligible = self.matching.request(
                job.balance,
                fresh=slot is None and (self.total is None or job.slot < self.total),
                end=self.total is not None and self.next_slot >= self.total,
                limits=self.limits,
            )
            job = Match(**vars(job), eligible=eligible)
        self.busy[i] = job, time.monotonic()
        self.conns[i].send(job)

    def __enter__(self):
        if self.slots is not None or torch.get_num_threads() != 1:
            raise RuntimeError("live generator requires single-threaded CPU workers")
        self.slots = Slots(self.capacity, self.rows, 512, fd=self.fd)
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
        for i, (job, t) in self.busy.items():
            self.emit(dict(section="pending", worker=i, **asdict(job), age=time.monotonic() - t))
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
        if "family" not in row:
            row["family"] = (
                equal.proposal(job.address, classes=job.classes).family
                if job.group == "equal"
                else "graph_scm"
            )
        if self.matching:
            self.matching.resolve(row)
        status = row["status"]
        self.outcomes[status] += 1
        self.emit(
            dict(
                section="attempt",
                worker=i,
                spare=self.total is not None and job.slot >= self.total,
                **row,
            )
        )
        if status == "accepted":
            self.ready[i] = row
            self.peak_ready = max(self.peak_ready, len(self.ready))
        else:
            if status in ("memory", "error"):
                self._stop(i)
            if i not in self.procs:
                self._spawn(i)
            if self.limits is None or self.limits[self._key(row)]:
                self._start(i, job.slot)
            else:
                self._start(i)

    def _pump(self, end, limit=None):
        # A ready producer holds just one result until it receives a write grant.
        remaining = min(0.05, end - time.monotonic())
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
        quota = Counter()
        for i, r in self.ready.items():
            task = bool(r["classes"])
            kind = self._key(r)
            if limits is not None and quota[kind] >= limits[kind]:
                continue
            quota[kind] += 1
            buckets[task].append(i)
            if len(buckets[task]) == size:
                return buckets[task]
        return []

    def compatible(self, size):
        counts = Counter(bool(row["classes"]) for row in self.ready.values())
        return sum(n // size for n in counts.values())

    def prime(self, size, *, timeout, depth=1):
        """Cold fill. Include no more than two full compatible batches in this phase."""
        if (
            not 1 <= size <= self.capacity
            or depth not in (1, 2)
            or self.workers < (depth + 1) * size - 1
        ):
            raise ValueError("invalid warmup depth or too few workers for the task buckets")
        start = time.monotonic()
        while self.compatible(size) < depth:
            if time.monotonic() - start >= timeout:
                raise TimeoutError("cold fill timed out")
            self._pump(start + timeout, len(self.ready) + 1)
        return time.monotonic() - start

    def batch(self, size, *, timeout, bank=None):
        """Without an explicit bank the caller gets an independent snapshot."""
        if not 1 <= size <= self.capacity or bank not in (None, 0, 1):
            raise ValueError("invalid staging request")
        begun = time.monotonic()
        end = begun + timeout
        while not (indices := self._choose(size, self.limits)):
            if time.monotonic() >= end or not self.busy:
                raise TimeoutError("no compatible batch before input deadline")
            self._pump(end)
        records = [self.ready.pop(i) for i in indices]
        start = time.monotonic()
        self.block_s = start - begun
        destination = 0 if bank is None else bank
        grants = [(destination, j, r["address"]) for j, r in enumerate(records)]
        try:
            for i, grant in zip(indices, grants, strict=True):
                self.conns[i].send(grant)
            for i, grant in zip(indices, grants, strict=True):
                conn = self.conns[i]
                if not conn.poll(max(0, end - time.monotonic())):
                    raise TimeoutError("producer handoff timed out")
                if conn.recv() != grant:
                    raise ValueError("mismatched producer handoff")
        except (EOFError, ConnectionError, OSError, ValueError) as error:
            self.emit(
                dict(section="handoff_error", rows=self.rows, reason=str(error), grants=grants)
            )
            self.outcomes["error"] += 1
            raise TimeoutError("incomplete producer handoff") from error
        batch = self.slots.view(destination, records)
        if bank is None:
            batch = batch.copy()
        self.copy_s = time.monotonic() - start
        if self.limits is not None:
            for row in records:
                self.limits[self._key(row)] -= 1
        for i, row in zip(indices, records, strict=True):
            self._start(i, prior=row)
        return batch

    def until(self, deadline):
        while time.monotonic() < deadline:
            self._pump(deadline)


def quotas(count, *, tall=False):
    """Match the exact schedule prefix, including the last partial tall block."""
    if type(count) is not int or count <= 0 or (not tall and count % 200):
        raise ValueError("expected complete 200-table blocks at 4096 rows")
    full, tail = divmod(count, 200)
    block = Counter((g, bool(c)) for g, c in _block(0, tall))
    result = Counter({key: v * full for key, v in block.items() if full})
    if tail:
        result.update((g, bool(c)) for g, c in _block(full, tall)[:tail])
    return result


def clock(live, *, batch_size, count, mfu, timeout, exact=False):
    """Stage one next batch during compute. Charge all excess wall time to the gate."""
    if count < 1 or batch_size < 1 or count % batch_size:
        raise ValueError("incomplete measurement block")
    rate = tables_per_second(live.rows, 512, mfu)
    pause = batch_size / rate
    if getattr(getattr(live, "plan", None), "stratified", False):
        if not exact:
            raise ValueError("stratified supply requires exact quotas")
        limits = strata.quotas(count)
    else:
        limits = quotas(count, tall=live.rows > 4096) if exact else None
    if limits and (sum(v for role, v in limits.items() if role[1]) % batch_size):
        raise ValueError("incompatible mix or batch size")
    groups = Counter()
    tasks = Counter()
    waits = []
    blocked = copied = user_wait = read = 0.0
    received = 0
    live.total = count if exact else None
    live.limits = limits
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
            input_wait_s=user_wait,
            input_wait_fraction=user_wait / elapsed,
            timer_s=elapsed - nominal - user_wait,
            copy_s=copied,
            block_s=blocked,
            max_prefetch_batches=1,
            shared_bytes=2 * live.slots.stride,
            received_tables=received,
            read_s=read,
            batches_staged=len(waits),
            groups=dict(groups),
            tasks=dict(tasks),
            ready_start=initial,
            ready_end=len(live.ready),
            peak_ready=live.peak_ready,
            outcomes=dict(live.outcomes - before),
        )

    for k in range(count // batch_size):
        begun = time.monotonic()
        remaining = timeout - (begun - start)
        if remaining < pause:
            status = "deadline"
            break
        try:
            data = live.batch(batch_size, timeout=remaining - pause, bank=k % 2)
        except TimeoutError:
            user_wait += max(0.0, time.monotonic() - max(prior, begun))
            status = "starved"
            break
        reading = time.monotonic()
        totals = data.check(batch_size, live.rows, 512)
        staged = time.monotonic()
        received += len(data.records)
        read += staged - reading
        user_wait += max(0.0, staged - max(prior, begun))
        copied += live.copy_s
        blocked += live.block_s
        live.until(prior)
        supplied = time.monotonic()
        waits.append(supplied - prior)
        for row in data.records:
            groups[row["group"]] += 1
            cls = bool(row["classes"])
            tasks["classification" if cls else "regression"] += 1
        given += batch_size
        live.emit(
            dict(
                section="batch",
                rows=live.rows,
                mfu=mfu,
                number=given // batch_size,
                slots=[r["slot"] for r in data.records],
                wait=waits[-1],
                input_wait=max(0.0, staged - max(prior, begun)),
                block=live.block_s,
                copy=live.copy_s,
                totals=totals,
                read=staged - reading,
                staged_at=staged - start,
                time=supplied - start,
            )
        )
        del data
        prior = supplied + pause
        now = time.monotonic()
        if now - last >= 15:
            r = summary(prior)
            print(
                f"stage=delivery rows={live.rows} mfu={mfu} tables={given}/{count} "
                f"wait={r['wait_fraction']:.4f} ready={len(live.ready)} outcomes={r['outcomes']}",
                flush=True,
            )
            last = now
    live.until(prior)
    result = summary(time.monotonic())
    result.update(
        section="delivery",
        status=status,
        peak_wait=max(waits, default=None),
        p95_wait=float(np.quantile(waits, 0.95)) if waits else None,
        passed=status == "complete"
        and received == count
        and result["elapsed"] <= timeout
        and result["wait_fraction"] < 0.05
        and not (limits and any(limits.values()))
        and not any(live.outcomes.get(k) for k in ("error", "crash")),
    )
    live.emit(result)
    return result
