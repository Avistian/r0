"""The isolated CPU side of the one-result producer protocol."""

import resource
import signal
import time
from dataclasses import asdict

from . import proposal_profile, reuse
from .measure import _memory


def run(conn, slots, timeout, memory, diagnostics, repeat, produce):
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
            if grant is False:
                del example
                continue
            if grant is None:
                return
            bank, offset, address = grant
            if address != job.address:
                raise ValueError("stale worker grant")
            slots.write(bank, offset, example, job.classes)
            del example
            conn.send(grant)
