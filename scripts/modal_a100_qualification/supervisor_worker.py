"""One Linux child subreaper per command, including detached descendants."""

import ctypes
import os
import signal
import subprocess
import sys
import time
from contextlib import suppress
from pathlib import Path


def descendants() -> set[int]:
    pending = [os.getpid()]
    found: set[int] = set()
    while pending:
        pid = pending.pop()
        for path in Path(f"/proc/{pid}/task").glob("*/children"):
            with suppress(FileNotFoundError):
                for value in path.read_text().split():
                    child = int(value)
                    if child not in found:
                        found.add(child)
                        pending.append(child)
    return found


def live_descendants_remain(stopped: list[bool]) -> bool:
    # The leader has already been waited for. Group shutdown can leave dead
    # grandchildren adopted by this subreaper, still listed in /proc.
    deadline = time.monotonic() + 0.5
    while True:
        try:
            pid, _ = os.waitpid(-1, os.WNOHANG)
        except ChildProcessError:
            return False
        if pid:
            continue
        # The multiprocessing resource tracker exits on EOF after the leader.
        # Only allow this grace period inside the original process group.
        for child in descendants():
            with suppress(ProcessLookupError):
                if os.getpgid(child) != os.getpgrp():
                    return True
        if stopped[0] or time.monotonic() >= deadline:
            return True
        time.sleep(0.01)


def main() -> int:
    libc = ctypes.CDLL(None, use_errno=True)
    prctl = libc.prctl
    prctl.argtypes = [ctypes.c_int, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_ulong]
    prctl.restype = ctypes.c_int
    if prctl(36, 1, 0, 0, 0) != 0:  # Linux PR_SET_CHILD_SUBREAPER
        raise OSError(ctypes.get_errno(), "could not enable owned command subreaper")
    stopped = [False]
    signal.signal(signal.SIGTERM, lambda _signum, _frame: stopped.__setitem__(0, True))
    process = subprocess.Popen(sys.argv[1:])
    while process.poll() is None and not stopped[0]:
        time.sleep(0.02)
    code = process.poll()
    orphaned = code is not None and not stopped[0] and live_descendants_remain(stopped)
    interrupted = stopped[0]
    deadline = time.monotonic() + 5
    while descendants():
        for pid in descendants():
            with suppress(ProcessLookupError):
                os.kill(pid, signal.SIGKILL)
        process.poll()
        with suppress(ChildProcessError):
            while os.waitpid(-1, os.WNOHANG)[0]:
                pass
        if time.monotonic() >= deadline:
            print("FAIL: descendant cleanup deadline exceeded", file=sys.stderr, flush=True)
            return 125
        time.sleep(0.01)
    if orphaned:
        print(
            "FAIL: command exited while owned descendants remained; descendants terminated",
            file=sys.stderr,
            flush=True,
        )
    return 124 if interrupted else 125 if orphaned else code if code is not None else 125


if __name__ == "__main__":
    raise SystemExit(main())
