"""Separate reserved RAM, cgroup high-water marks and sampled process memory."""

import os
from contextlib import suppress
from pathlib import Path


def _integer(path):
    try:
        n = int(path.read_text())
        return n if n >= 0 else None
    except (ValueError, OSError):
        return None


def _totals(base, pids):
    rss = []
    pss = []
    for pid in pids:
        path = base / str(pid)
        with suppress(ValueError, OSError, IndexError):
            rss.append(int((path / "statm").read_text().split()[1]) * os.sysconf("SC_PAGE_SIZE"))
        with suppress(ValueError, OSError, IndexError):
            for line in (path / "smaps_rollup").read_text().splitlines():
                if line.startswith("Pss:"):
                    pss.append(int(line.split()[1]) * 1024)
                    break
    return dict(
        processes=len(pids),
        rss_processes=len(rss),
        rss=sum(rss) if len(rss) == len(pids) else None,
        pss_processes=len(pss),
        pss=sum(pss) if len(pss) == len(pids) else None,
    )


def snapshot(step, pids, limit, *, root=Path("/")):
    """Never infer container usage by summing forked workers' RSS."""
    if not pids or len(set(pids)) != len(pids) or limit <= 0:
        raise ValueError("invalid process list or limit")
    base = root / "sys/fs/cgroup"
    peak = current = maximum = kind = None
    for interface, paths in (
        ("v2", ("memory.peak", "memory.current", "memory.max")),
        (
            "v1",
            (
                "memory/memory.max_usage_in_bytes",
                "memory/memory.usage_in_bytes",
                "memory/memory.limit_in_bytes",
            ),
        ),
    ):
        values = [_integer(base / name) for name in paths]
        if values[1] is not None:
            peak, current, maximum = values
            kind = interface
            break
    return dict(
        section="host-memory",
        step=step,
        limit=limit,
        cgroup=kind,
        peak=peak,
        current=current,
        maximum=maximum,
        bound_matches=maximum == limit,
        **_totals(root / "proc", pids),
    )


def monitor(emit, learner_pid, phase):
    from . import gpu_budget

    limit = gpu_budget.resources(phase)["memory"][1] * 2**20
    last = None
    interval = 5 if phase in (*gpu_budget.CHAINS, *gpu_budget.COMPACT_HOST) else 30

    def report(step, workers, clock, *, final=False):
        nonlocal last
        if not final and last is not None and clock - last < interval:
            return
        last = clock
        pids = [os.getpid(), learner_pid, *(proc.pid for _, proc in workers.values())]
        row = snapshot(step, pids, limit)
        emit(row)
        print(
            f"stage=host_memory group={step} limit_bytes={limit} "
            f"current_bytes={row['current']} cgroup_peak_bytes={row['peak']} "
            f"bound_matches={row['bound_matches']} "
            f"sampled_pss_bytes={row['pss']}",
            flush=True,
        )

    return report
