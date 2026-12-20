"""Run a single shape at a time with an A100-equivalent CPU demand clock."""

import time
from dataclasses import asdict, dataclass

from . import equal, graph, stream


@dataclass(frozen=True)
class Case:
    rows: int
    count: int
    batch: int
    mfu: float
    limit: int
    offset: int
    workers: int = 63

    @property
    def name(self):
        return f"{self.rows}-mfu{round(self.mfu * 100)}"

    @property
    def memory(self):
        # Bound worker-private growth independently of imported libraries.
        return min(3600, (104 * 1024) // self.workers)


def cases(phase):
    if phase == "soak":
        return (
            Case(4096, 15200, 4, 0.5, 1938, 10_100_000, 63),
            Case(10000, 189, 1, 0.5, 79, 11_100_000, 63),
            Case(10240, 189, 1, 0.5, 79, 12_100_000, 63),
            Case(25000, 120, 1, 0.5, 131, 13_100_000, 40),
            Case(60000, 90, 1, 0.5, 303, 14_100_000, 30),
            Case(4096, 400, 2, 0.4, 76, 15_100_000, 63),
            Case(10000, 90, 1, 0.4, 51, 16_100_000, 45),
            Case(10240, 90, 1, 0.4, 52, 17_100_000, 45),
            Case(25000, 70, 1, 0.4, 98, 18_100_000, 35),
            Case(60000, 48, 1, 0.4, 208, 19_100_000, 24),
            Case(4096, 400, 2, 0.3, 97, 20_100_000, 63),
            Case(10000, 74, 1, 0.3, 53, 21_100_000, 37),
            Case(10240, 74, 1, 0.3, 54, 22_100_000, 37),
            Case(25000, 54, 1, 0.3, 99, 23_100_000, 27),
            Case(60000, 40, 1, 0.3, 228, 24_100_000, 20),
        )
    if phase == "pace":
        return (
            Case(4096, 1600, 4, 0.5, 260, 1_000_000),
            Case(10240, 100, 2, 0.5, 55, 5_000_000),
        )
    if phase == "sprint":
        return (
            Case(4096, 800, 4, 0.5, 150, 1_000_000),
            Case(10000, 70, 2, 0.5, 46, 4_000_000),
            Case(10240, 70, 2, 0.5, 46, 5_000_000),
            Case(25000, 30, 1, 0.5, 47, 3_000_000, 45),
            Case(60000, 16, 1, 0.5, 75, 2_000_000, 28),
        )
    if phase == "delivery":
        return (
            Case(4096, 1600, 4, 0.5, 305, 1_000_000),
            Case(60000, 40, 1, 0.5, 180, 2_000_000),
            Case(25000, 56, 1, 0.5, 90, 3_000_000),
            Case(10000, 72, 2, 0.5, 60, 4_000_000),
            Case(10240, 72, 2, 0.5, 60, 5_000_000),
        )
    raise ValueError("unrecognized delivery phase")


def run(phase, emit):
    for case in cases(phase):
        _run(case, emit, soak=phase == "soak")


def _run(case, output, *, soak):
    def emit(row):
        output(dict(trial=case.name, **row))

    memory = case.memory if soak else 1640
    depth = 2 if soak else 1

    print(
        f"stage=delivery start rows={case.rows} workers={case.workers} "
        f"target={case.mfu} limit={case.limit}",
        flush=True,
    )
    emit(
        dict(
            section="case",
            memory=memory,
            prime_batches=depth,
            graph_version=graph.VERSION,
            equal_version=equal.VERSION,
            **asdict(case),
        )
    )
    start = time.monotonic()
    with stream.Live(
        case.rows,
        workers=case.workers,
        batch_size=case.batch,
        offset=case.offset,
        emit=emit,
        memory=memory,
        proposal_timeout=min(210, case.limit),
    ) as pool:
        try:
            pool.prime(case.batch, timeout=min(case.limit * 0.6, 55), depth=depth)
        except TimeoutError:
            print(f"stage=delivery cold_timeout rows={case.rows}", flush=True)
            emit(dict(section="delivery", rows=case.rows, status="cold_timeout", passed=False))
            return
        cold = time.monotonic() - start
        print(
            f"stage=delivery ready rows={case.rows} cold={cold:.3f} ready={len(pool.ready)}",
            flush=True,
        )
        emit(
            dict(
                section="cold",
                rows=case.rows,
                cold_s=cold,
                ready=len(pool.ready),
                outcomes=dict(pool.outcomes),
            )
        )
        result = stream.clock(
            pool,
            batch_size=case.batch,
            count=case.count,
            mfu=case.mfu,
            timeout=case.limit - cold,
            exact=soak or case.rows == 4096,
        )
        print(f"stage=delivery end result={result}", flush=True)
    emit(
        dict(
            section="drain",
            rows=case.rows,
            wall=time.monotonic() - start,
            outcomes=dict(pool.outcomes),
        )
    )
