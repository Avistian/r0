"""Isolate single-threaded CPU measurements in fresh Linux processes."""

import json
import os
import resource
import selectors
import signal
import time
from pathlib import Path

from .graph import Refused


def _memory():
    return [
        int(s) * os.sysconf("SC_PAGE_SIZE")
        for s in Path("/proc/self/statm").read_text().split()[:2]
    ]


def _child(work, case, fd, timeout, memory):
    signal.signal(signal.SIGALRM, signal.SIG_DFL)
    signal.alarm(timeout)
    vm, rss = _memory()
    if memory:
        ceiling = vm + memory * 2**20
        resource.setrlimit(resource.RLIMIT_AS, (ceiling, ceiling))
    cpu, start = time.process_time(), time.monotonic()
    try:
        try:
            row = dict(status="ok", **work(case))
        except Refused as exc:
            row = dict(status="refused", reason=str(exc)[:650])
        except Exception as exc:
            row = dict(status="error", error=type(exc).__name__, reason=str(exc)[:650])
        row.update(
            wall=time.monotonic() - start, cpu=time.process_time() - cpu, initial_kib=rss // 1024
        )
        buf = json.dumps(row, allow_nan=False).encode()
        with os.fdopen(fd, "wb") as pipe:
            pipe.write(buf)
        os._exit(0)
    except BaseException:
        os._exit(70)


def isolate(work, cases, *, workers=1, timeout=300, memory=0):
    """Time the body after fork, record the child's lifetime high-water RSS including imports.

    No worker replacement for a failed case. A parent crash, an exception in
    the consumer or generator close must not leave unattended children.
    """
    if not 1 <= workers <= 64 or not 1 <= timeout <= 1800 or memory < 0:
        raise ValueError("invalid isolated measurement budget")
    todo, active, done = iter(cases), {}, False
    with selectors.DefaultSelector() as selector:
        try:
            while active or not done:
                while len(active) < workers and not done:
                    try:
                        case = next(todo)
                    except StopIteration:
                        done = True
                        break
                    fd, writer = os.pipe()
                    started = time.monotonic()
                    try:
                        pid = os.fork()
                    except BaseException:
                        os.close(fd)
                        os.close(writer)
                        raise
                    if not pid:
                        os.close(fd)
                        _child(work, case, writer, timeout, memory)
                    os.close(writer)
                    active[fd] = pid, case, started
                    selector.register(fd, selectors.EVENT_READ)
                if not active:
                    break
                for event, _ in selector.select():
                    fd = event.fd
                    pid, case, started = active[fd]
                    selector.unregister(fd)
                    with os.fdopen(fd, "rb") as pipe:
                        payload = pipe.read()
                    _, status, usage = os.wait4(pid, 0)
                    del active[fd]
                    code = os.waitstatus_to_exitcode(status)
                    if code or not payload:
                        state = "timeout" if code == -signal.SIGALRM else "crash"
                        row = dict(status=state, exitcode=code, wall=time.monotonic() - started)
                    else:
                        row = json.loads(payload)
                    yield case, {**row, "peak_kib": usage.ru_maxrss}
        finally:
            for fd, (pid, _, _) in active.items():
                os.close(fd)
                os.kill(pid, signal.SIGKILL)
                os.waitpid(pid, 0)
