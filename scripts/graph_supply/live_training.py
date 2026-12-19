"""An isolated GPU process consumes double-buffered CPU batches, one update at a time."""

import math
import tempfile
import time
from contextlib import contextmanager
from dataclasses import dataclass, replace

import torch

from . import graph, learner, reuse, strata, stream, transfer
from .transport import Slots


@contextmanager
def backing(rows):
    # Anonymous local temporary file, usable by a fresh interpreter via pass_fds.
    # No CUDA context is inherited by a generator, including replacement workers.
    with tempfile.TemporaryFile() as f:
        f.truncate(Slots.size(1, rows, 512))
        yield f


def consume(case, connection, slots, device, update):
    previous = connection.recv()
    for i in range(1, case.count + 1):
        message = connection.recv()
        arrival = time.monotonic()
        bank = (i - 1) % 2
        if message["step"] != i or message["bank"] != bank or len(message["records"]) != 1:
            raise ValueError("wrong training bank or step")
        cpu = slots.view(bank, message["records"])
        record = cpu.records[0]
        tensors = learner.tensors(cpu, device=device)
        loaded = time.monotonic()
        # The synchronous host->device copy completed. The producer may reuse this bank.
        connection.send(("copied", i))
        metrics = update(tensors, i)
        done = time.monotonic()
        row = dict(
            step=i,
            slot=record["slot"],
            address=record["address"],
            group=record["group"],
            input_s=arrival - previous,
            transfer_s=loaded - arrival,
            wait_s=loaded - previous,
            train_s=done - loaded,
            finished=done,
            **metrics,
        )
        connection.send(("step", row))
        previous = done


def summarize(case, receipts, start, *, batch_size=1):
    if len(receipts) * batch_size != case.count or any(
        row["step"] != i or row["count"] != batch_size for i, row in enumerate(receipts, 1)
    ):
        raise ValueError("incomplete learner clock")
    for key, plural in (("slot", "slots"), ("address", "addresses")):
        values = [r.get(plural, [r[key]]) for r in receipts]
        if (
            any(len(v) != batch_size for v in values)
            or len({i for v in values for i in v}) != case.count
        ):
            raise ValueError("repeated training input")
    elapsed = receipts[-1]["finished"] - start
    previous = start
    for row in receipts:
        if (
            min(row["input_s"], row["transfer_s"], row["wait_s"], row["train_s"]) < 0
            or not math.isclose(row["input_s"] + row["transfer_s"], row["wait_s"], abs_tol=1e-8)
            or not math.isclose(
                row["train_s"] + row["wait_s"], row["finished"] - previous, abs_tol=1e-8
            )
        ):
            raise ValueError("invalid learner timing")
        previous = row["finished"]
    wait = sum(r["wait_s"] for r in receipts)
    if isinstance(case, transfer.Transfer):
        result = transfer.results(case, receipts, elapsed, wait)
    else:
        result = learner.rates(
            receipts,
            rows=case.rows,
            features=512,
            elapsed=elapsed,
            wait=wait,
            pooled=case.pooled,
            schedule=case.plan.options()["schedule"]
            if getattr(case, "measured_lookup", False)
            else None,
        )
    return dict(
        input_s=sum(r["input_s"] for r in receipts),
        transfer_s=sum(r["transfer_s"] for r in receipts),
        **result,
    )


@dataclass(frozen=True)
class Job:
    rows: int
    count: int
    workers: int
    offset: int
    pooled: bool = False
    stratified: bool = False
    matching: bool = False
    diagnostics: bool = False
    repeat: bool = False


def configuration(phase):
    if phase in transfer.CASES:
        return transfer.CASES[phase]
    # At least two full waves, even at the most expensive stage.
    return {
        "live": Job(4096, 200, 62, 31_100_000),
        "live25": Job(25000, 36, 16, 32_100_000),
        "live60": Job(60000, 12, 6, 33_100_000),
        "mixed4": Job(4096, 200, 62, 34_100_000, pooled=True, stratified=True),
        "flex4": Job(4096, 200, 62, 51_100_000, pooled=True, stratified=True, matching=True),
        "reuse4": Job(
            4096, 200, 62, 54_100_000, pooled=True, stratified=True, matching=True, repeat=True
        ),
        "exact4": Job(
            4096, 200, 62, 56_100_000, pooled=True, stratified=True, matching=True, repeat=True
        ),
        "rates4": Job(
            4096, 200, 62, 57_100_000, pooled=True, stratified=True, matching=True, repeat=True
        ),
        "tail4": Job(
            4096, 200, 62, 55_100_000, pooled=True, stratified=True, matching=True, repeat=True
        ),
        "ramp4": Job(
            4096, 200, 62, 52_100_000, pooled=True, stratified=True, matching=True, diagnostics=True
        ),
        "mixed25": Job(25000, 36, 16, 35_100_000, pooled=True),
        "mixed60": Job(60000, 12, 6, 36_100_000, pooled=True),
    }[phase]


def _receive(connection, expected, deadline, live=None):
    while not connection.poll():
        now = time.monotonic()
        if now >= deadline:
            raise TimeoutError("learner stopped reporting updates")
        if live is None:
            connection.poll(min(0.1, deadline - now))
        else:
            live.until(min(now + 0.001, deadline))
    tag, data = connection.recv()
    if tag != expected:
        raise ValueError(f"expected {expected}, received {tag}")
    return data


def supply(case, connection, fd, emit, deadline, *, batch_size=1, memory=None, pinned=False):
    """Prepare a single future batch during the previous optimizer update."""
    cold = time.monotonic()
    uses = {}
    entries = []
    with stream.Live(
        case.rows,
        workers=case.workers,
        batch_size=batch_size,
        prune=pinned,
        offset=case.offset,
        emit=emit,
        memory=memory or min(3600, (104 * 1024) // case.workers),
        proposal_timeout=210,
        fd=fd,
        stratified=case.stratified,
        matching=case.matching,
        repeat=case.repeat,
        diagnostics=getattr(case, "diagnostics", False),
    ) as live:
        live.total = case.count
        live.limits = (
            strata.quotas(case.count)
            if case.stratified
            else stream.quotas(case.count, tall=case.rows > 4096)
        )
        live.prime(batch_size, timeout=min(65, deadline - time.monotonic()), depth=2)
        start = time.monotonic()
        emit(dict(section="cold", seconds=start - cold, ready=len(live.ready), start=start))
        connection.send(start)

        def finish():
            result = _receive(connection, "step", deadline, live)
            if result["step"] != len(entries) + 1:
                raise ValueError("unexpected training response")
            expected = uses.pop(result["step"])
            for key in expected.keys() - {"block_s", "copy_s"}:
                if result[key] != expected[key]:
                    raise ValueError("learner received the wrong table")
            entries.append(result)
            emit(
                dict(
                    section="update",
                    **expected,
                    **{k: v for k, v in result.items() if k not in expected},
                )
            )

        for step in range(1, case.count // batch_size + 1):
            bank = (step - 1) % 2
            data = live.batch(batch_size, timeout=deadline - time.monotonic(), bank=bank)
            row = data.records[0]
            uses[step] = dict(
                address=row["address"],
                slot=row["slot"],
                group=row["group"],
                classification=bool(row["classes"]),
                block_s=live.block_s,
                copy_s=live.copy_s,
            )
            if pinned:
                uses[step].update(
                    slots=[r["slot"] for r in data.records],
                    addresses=[r["address"] for r in data.records],
                )
            connection.send(dict(step=step, bank=bank, records=data.records))
            if step > 1:
                finish()
            if _receive(connection, "copied", deadline, live) != step:
                raise ValueError("unacknowledged staging bank")
        finish()
        if uses or any(live.limits.values()):
            raise ValueError("missing scheduled training inputs")
        result = summarize(case, entries, start, batch_size=batch_size)
        return dict(**result, cold_s=start - cold, outcomes=dict(live.outcomes))


def accelerator(phase, fd, connection):
    """Run only in a fresh interpreter. Never fork from the CUDA process."""
    from pathlib import Path

    from . import a100, graph

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    graph.install(Path("/packet/upstream"))
    case = configuration(phase)
    slots = Slots(1, case.rows, 512, fd=fd)
    notes = []
    device = a100.setup(notes.append)
    if isinstance(case, transfer.Transfer):
        transfer.receive(case, device, slots, connection, consume)
        return
    trainers = {}
    options = {}
    for spec in a100.stage_cases():
        if spec.rows != case.rows:
            continue
        if case.pooled:
            spec = replace(spec, packed=True, pooled=True)
        key = spec.classification
        print(f"stage=warmup case={spec.name} preparing fixed input", flush=True)
        example = a100.resident_input(spec, device, notes.append)
        trainers[key] = learner.Training(key, device=device)
        options[key] = a100.settings(spec)
        row = a100.warm(trainers[key], example, options[key], 1)
        torch.cuda.synchronize()
        notes.append(dict(section="warmup", name=spec.name, **row, **a100.memory()))
        print(
            f"stage=warmup case={spec.name} loss={row['loss']:.5f} "
            f"peak_gib={a100.memory()['peak_gib']:.2f}",
            flush=True,
        )
        del example
    torch.cuda.reset_peak_memory_stats()

    def update(batch, i):
        start = time.monotonic()
        result = trainers[batch.classification].update(
            batch, step=i + 1, **options[batch.classification]
        )
        torch.cuda.synchronize()
        stats = a100.memory()
        print(
            f"stage=training step={i}/{case.count} seconds={time.monotonic() - start:.3f} "
            f"loss={result['loss']:.5f} grad_norm={result['grad_norm']:.3f} "
            f"allocated_gib={stats['allocated_gib']:.2f} reserved_gib={stats['reserved_gib']:.2f} "
            f"peak_gib={stats['peak_gib']:.2f}",
            flush=True,
        )
        return dict(**result, **stats)

    connection.send(("ready", notes))
    consume(case, connection, slots, device, update)
    slots.close()


def _run(phase, emit, deadline):
    import subprocess
    import sys
    from dataclasses import asdict
    from multiprocessing import Pipe

    if torch.cuda.is_initialized():
        raise RuntimeError("CPU supervision must precede CUDA")
    case = configuration(phase)
    start = time.monotonic()
    paced = isinstance(case, transfer.Transfer)
    stage = "transfer" if paced else "training"
    details = dict(asdict(case), graph_version=graph.VERSION)
    if case.stratified:
        details["schedule"] = strata.MATCHED_VERSION if case.matching else strata.VERSION
    if case.repeat:
        details["schedule"] = reuse.VERSION
    emit(dict(section="case", **details))
    print(f"stage=setup phase={phase} workers={case.workers} tables={case.count}", flush=True)
    with backing(case.rows) as shared:
        parent, child = Pipe()
        cmd = [
            sys.executable,
            "-BPu",
            "-m",
            "graph_supply.live_training",
            phase,
            str(shared.fileno()),
            str(child.fileno()),
        ]
        with (
            parent,
            child,
            subprocess.Popen(cmd, pass_fds=(shared.fileno(), child.fileno())) as process,
        ):
            child.close()
            try:
                for note in _receive(parent, "ready", deadline):
                    emit(note)
                print(f"stage={stage} start rows={case.rows} width=512", flush=True)
                result = supply(case, parent, shared.fileno(), emit, deadline)
                if process.wait(timeout=15):
                    raise RuntimeError("learner exited abnormally")
                emit(
                    dict(
                        section="live", status="complete", wall_s=time.monotonic() - start, **result
                    )
                )
                if paced:
                    print(
                        f"stage=transfer tables={result['tables']} "
                        f"wait={result['wait_fraction']:.5f} "
                        f"overrun={result['overrun_fraction']:.5f}",
                        flush=True,
                    )
                    return
                print(
                    f"stage=training mfu={result['mfu']:.5f} wait={result['wait_fraction']:.5f} "
                    f"tables={result['tables']}",
                    flush=True,
                )
            except Exception as exc:
                emit(
                    dict(
                        section="live", status="failed", reason=f"{type(exc).__name__} {exc}"[:300]
                    )
                )
                raise
            finally:
                if process.poll() is None:
                    process.kill()


def run(phase, emit):
    deadline = time.monotonic() + (572 if phase in ("ramp4", "tail4", "exact4", "rates4") else 512)
    _run(phase, emit, deadline)
    for name in transfer.followups(phase):
        _run(name, lambda event, key=name: transfer.record(emit, key, event), deadline)


if __name__ == "__main__":
    import sys
    from multiprocessing.connection import Connection

    with Connection(int(sys.argv[3])) as pipe:
        accelerator(sys.argv[1], int(sys.argv[2]), pipe)
