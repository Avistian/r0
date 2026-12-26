"""A complete variable-size training interval on one supervised A100."""

import subprocess
import sys
import time
from collections import Counter, deque
from dataclasses import asdict, replace
from multiprocessing import Pipe
from multiprocessing.connection import Connection
from pathlib import Path

import torch

from . import (
    a100,
    demand,
    equal,
    forest,
    gpu_budget,
    graph,
    input_replay,
    learner,
    observation,
    relay,
    routing,
    sizes,
    strata,
    variable,
)
from .variable_pool import Farm, Pages, Rolling, backing, cases
from .variable_pool import configuration as configuration


def _head(group):
    return bool(strata.role(group.slots[0])[1])


def batch_flops(row, case, groups, profile):
    n, f, b = row["rows"], row["width"], row["count"]
    args = n, f, demand.context_size(n), row["classification"]
    if case is not None and case.calibrated:
        schedule = case.schedule(groups[row["gid"]]).balanced().options()["schedule"]
        return 3 * demand.batch_forward_flops(*args, b, schedule, profile=profile)
    return 3 * b * demand.forward_flops(*args, pooled=True, profile=profile)


def summarize(rows, start, *, case=None, groups=None, profile="paper"):
    elapsed = rows[-1]["finished"] - start
    tables = sum(r["count"] for r in rows)
    wait = sum(r["wait_s"] for r in rows)
    work = sum(batch_flops(r, case, groups, profile) for r in rows)
    if not 0 <= wait < elapsed:
        raise ValueError("invalid input interval")
    return dict(
        tables=tables,
        steps=sum(r["stepped"] for r in rows),
        seconds=elapsed,
        flops=work,
        mfu=work / (demand.PEAK * elapsed),
        tables_per_second=tables / elapsed,
        wait_s=wait,
        wait_fraction=wait / elapsed,
        wait_passed=wait / elapsed < 0.05,
        input_s=sum(r["input_s"] for r in rows),
        transfer_s=sum(r["transfer_s"] for r in rows),
        peak_gib=max(r["peak_gib"] for r in rows),
    )


def _device(pipe, emit):
    kind, notes = pipe.recv()
    if kind == "failure":
        raise RuntimeError(f"CUDA learner: {notes}")
    if kind != "ready":
        raise RuntimeError("missing device confirmation")
    for note in notes:
        emit(note)


def _prefill(farm, pipe, deadline, *, wait_for_device):
    if not farm.board:
        while not all(gid in farm.ready for gid in range(min(2, len(farm.groups)))):
            farm.poll(deadline)
        return
    first = farm.series.ends[0]
    initial = sum(len(farm.groups[i].slots) for i in farm.pages if i < first)
    target = min(farm.case.prefill, max(1, initial // 3))
    while (
        wait_for_device or sum(len(farm.groups[i].slots) for i in farm.ready if i < first) < target
    ):
        if farm.poll(deadline, pipe if wait_for_device else None):
            _device(pipe, farm.emit)
            wait_for_device = False


def serve(
    case,
    fd,
    pipe,
    deadline,
    emit,
    *,
    make=variable.make,
    wait_for_device=False,
    monitor=None,
    replay=None,
    series=None,
    profile="paper",
    claims=None,
):
    """Preserve the complete inventory and log the realized microbatch order."""
    cold = time.monotonic()
    if series is None:
        series = relay.Series((case,))
    if replay is not None and (
        case != replay.case
        or not isinstance(case, Rolling)
        or getattr(replay, "sources", (case,)) != series.cases
    ):
        raise ValueError("incompatible input replay")
    grants = () if replay is None else replay.grants
    with Farm(
        case,
        fd,
        emit,
        make=make,
        replay=grants,
        strict_replay=replay is not None,
        series=series,
        claims=claims,
    ) as farm:
        total = len(farm.groups)
        _prefill(farm, pipe, deadline, wait_for_device=wait_for_device)
        if monitor is not None:
            monitor(0, farm.workers, time.monotonic())
        ready_tables = sum(len(farm.groups[i].slots) for i in farm.ready)
        start = time.monotonic()
        emit(
            dict(
                section="cold",
                seconds=start - cold,
                ready=len(farm.ready),
                ready_tables=ready_tables,
                start=start,
                groups=total,
            )
        )
        pipe.send(start)
        entries = []
        expected = deque()
        sent = 0
        elapsed_wait = 0.0
        while len(entries) < total:
            gid = series.pick(sent, farm.ready) if farm.board else sent
            if replay is not None and sent < total:
                gid = replay.order[sent]
            if farm.active is None and gid in farm.ready:
                if case.calibrated:
                    emit(
                        dict(
                            section="buffer",
                            gid=gid,
                            ready=list(farm.ready),
                            open_groups=sorted(farm.pages),
                            page=farm.pages[gid],
                        )
                    )
                job = farm.take(gid=gid)
                if replay is not None:
                    job["expected_sha256"] = replay.expected(gid)
                expected.append((gid, [r["address"] for r in job["records"]]))
                pipe.send(job)
                sent += 1
            if farm.poll(deadline, pipe):
                stage, item = pipe.recv()
                if stage == "failure":
                    raise RuntimeError(f"CUDA learner: {item}")
                if stage == "copied":
                    farm.release(item)
                    continue
                if stage != "step" or expected.popleft() != (item["gid"], item["addresses"]):
                    raise ValueError("learner received the wrong microbatch")
                entries.append(item)
                emit(dict(section="update", **item))
                if monitor is not None:
                    monitor(
                        len(entries), farm.workers, time.monotonic(), final=len(entries) == total
                    )
                if case.calibrated and not item.get("compact_log"):
                    elapsed_wait += item["wait_s"]
                    wait = elapsed_wait / (item["finished"] - start)
                    print(
                        f"stage=feeder group={len(entries)}/{total} gid={item['gid']} "
                        f"ready={len(farm.ready)} "
                        f"wait={wait:.5f} accepted={farm.outcomes['accepted']} "
                        f"refused={farm.outcomes['refused']}",
                        flush=True,
                    )
        farm.complete()
        summary = summarize(entries, start, case=case, groups=farm.groups, profile=profile)
        if expected or summary["tables"] != series.total:
            raise ValueError("incomplete training interval")
        return dict(
            **summary,
            cold_s=start - cold,
            outcomes=dict(farm.outcomes),
            extra=dict(farm.extra),
            peak_worker_kib=farm.peak_kib,
            peak_in_flight=farm.peak_in_flight,
            peak_ready_tables=farm.peak_ready_tables,
            full_copy_s=sum(r.get("full_copy_s", r["transfer_s"]) for r in entries),
        )


def _overlap(case, series, pages, pipe, device, windows, boundary, session):
    from . import pinned, step_training

    groups = series.groups
    ready_first = isinstance(case, Rolling)

    def head(group):
        return bool(case.role(group.slots[0])[1])

    remaining = Counter((series.index(i), head(g)) for i, g in enumerate(groups))
    seen = ordinal = 0
    cursor = session.cursor if session else 0

    def update(batch, i, *, source=None):
        nonlocal seen, ordinal
        segment = series.index(i - 1)
        if series.index(ordinal) != segment:
            raise ValueError("loader crossed a window boundary")
        ordinal += 1
        group = groups[i - 1]
        key = head(group)
        if key != batch.classification:
            raise ValueError("unexpected task in staging page")
        remaining[segment, key] -= 1
        plan = case.schedule(group).balanced()
        with step_training.interval(device) as span:
            last = not remaining[segment, key]
            if session is not None:
                result = session.add(batch, last=last, source=source, **plan.options())
            else:
                result = windows[key].add(batch, last=last, **plan.options())
        stats = a100.memory() if device.type == "cuda" else dict(peak_gib=0)
        if (boundary is not None or session is not None) and ordinal == series.ends[segment]:
            if any(w.pending for w in windows.values()):
                raise ValueError("pending optimizer window at boundary")
            if session is not None:
                expected = cursor + sum(c.count for c in series.cases[: segment + 1])
                session.boundary(expected, end=ordinal == len(groups))
            elif boundary is not None:
                boundary(segment)
        seen += result["count"]
        if not result.get("compact_log"):
            print(
                f"stage=training group={ordinal}/{len(groups)} gid={i - 1} tables={seen} "
                f"rows={plan.rows} width={plan.width} batch={plan.batch} "
                f"loss={result['loss']:.5f} grad_norm={result['grad_norm']} "
                f"peak_gib={stats['peak_gib']:.2f}{result.get('progress_suffix', '')}",
                flush=True,
            )
        return dict(**result, **stats, **span)

    pinned.consume(
        len(groups),
        pipe,
        pages,
        device,
        update,
        groups=groups,
        ready_first=ready_first,
        record_inputs=session is not None,
        prepare=getattr(session, "prepare_batch", None),
    )


def consume(
    case, pages, pipe, device, windows, *, series=None, boundary=None, session=None, replay=None
):
    if session is not None and (
        session.windows is not windows
        or session.stage != case.stage
        or boundary is not None
        or not case.calibrated
    ):
        raise ValueError("incompatible paired training session")
    if case.calibrated:
        if series is None:
            series = relay.Series((case,))
        if series.cases[0] != case:
            raise ValueError("unexpected first window")
        if session is not None:
            session.verify_series(series, replay=replay)
        return _overlap(case, series, pages, pipe, device, windows, boundary, session)
    if series is not None or boundary is not None:
        raise ValueError("overlap requires calibrated staging")
    groups = case.series()
    remaining = Counter(map(_head, groups))
    done = 0
    start = previous = pipe.recv()
    for gid, group in enumerate(groups):
        job = pipe.recv()
        arrival = time.monotonic()
        if job["gid"] != gid:
            raise ValueError("unexpected group")
        batch = pages.read(group, job)
        tensors = learner.tensors(batch, device=device)
        loaded = time.monotonic()
        pipe.send(("copied", gid))
        key = _head(group)
        remaining[key] -= 1
        last = gid + 1 == len(groups) if case.shared else remaining[key] == 0
        spec = sizes.case(group.rows, group.width, key)
        result = windows[key].add(tensors, last=last, **a100.settings(spec))
        if device.type == "cuda":
            torch.cuda.synchronize()
            stats = a100.memory()
        else:
            stats = dict(peak_gib=0)
        finished = time.monotonic()
        done += result["count"]
        row = dict(
            gid=gid,
            rows=group.rows,
            width=group.width,
            addresses=[r["address"] for r in batch.records],
            input_s=arrival - previous,
            transfer_s=loaded - arrival,
            wait_s=loaded - previous,
            train_s=finished - loaded,
            finished=finished,
            **result,
            **stats,
        )
        pipe.send(("step", row))
        previous = finished
        print(
            f"stage=training group={gid + 1}/{len(groups)} tables={done}/{case.count} "
            f"rows={group.rows} width={group.width} head={'class' if key else 'reg'} "
            f"loss={result['loss']:.5f} grad_norm={result['grad_norm']} "
            f"peak_gib={stats['peak_gib']:.2f} "
            f"wait_s={row['wait_s']:.4f} tables_per_second={done / (finished - start):.3f}",
            flush=True,
        )


def _compiled(case, fd, pipe, series):
    from . import stability, step_schedule, step_sweep, step_training

    notes = []
    device = a100.setup(notes.append, optimizer="adamw-fused")
    warm = replace(step_schedule.select(313, 36), batch=4)
    windows = {}
    for head in (True, False):
        engine = stability.make(case.stage, head, steps=10000, device=device)
        step_training.proof(
            engine, step_sweep._resident(warm, head, device), warm.options(), notes.append
        )
        windows[head] = learner.Window(engine, initial=2)
    torch.cuda.reset_peak_memory_stats()
    with Pages(case, fd, series=series) as pages, step_training.flash():
        pipe.send(("ready", notes))
        consume(case, pages, pipe, device, windows, series=series)
    if any(w.pending for w in windows.values()):
        raise ValueError("unapplied table gradients")


def accelerator(phase, fd, pipe):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    graph.install(Path("/packet/upstream"))
    sources = cases(phase)
    case = sources[0]
    if case.calibrated:
        return _compiled(case, fd, pipe, relay.Series(sources))
    notes = []
    device = a100.setup(notes.append)
    shared = learner.Training(None, device=device) if case.shared else None
    windows = {}
    for i, head in enumerate((True, False), 1):
        engine = shared or learner.Training(head, device=device)
        spec = replace(sizes.case(185, 24, head), batch_size=4)
        row = a100.warm(engine, sizes.inputs(spec, device), a100.settings(spec), i if shared else 1)
        torch.cuda.synchronize()
        notes.append(dict(section="warmup", name=spec.name, **row, **a100.memory()))
        windows[head] = learner.Window(engine, initial=2 if shared else 1)
    if shared:
        windows[False] = windows[True]
    torch.cuda.reset_peak_memory_stats()
    with Pages(case, fd) as pages:
        pipe.send(("ready", notes))
        consume(case, pages, pipe, device, windows)
    if any(w.pending for w in windows.values()):
        raise ValueError("unapplied table gradients")


def run(phase, emit):
    if torch.cuda.is_initialized():
        raise RuntimeError("CPU supervision must precede CUDA")
    begin = time.monotonic()
    # The outer guard stops the child 35s before the container deadline.
    # A short linked probe returns a smaller packet, leaving 20s for teardown.
    reserve = 55 if phase == "linked" else 65
    deadline = begin + gpu_budget.resources(phase)["timeout"] - reserve
    sources = cases(phase)
    case = sources[0]
    series = relay.Series(sources)
    emit(
        dict(
            section="case",
            graph_version=graph.VERSION,
            recorded_spans=case.calibrated,
            filter_version=forest.VERSION,
            signal_version=forest.SIGNAL_VERSION,
            batch_version=getattr(case, "batch_version", None),
            balance_version=getattr(case, "balance_version", None),
            observation_version=observation.VERSION if case.recipe == observation.RECIPE else None,
            equal_version=equal.VERSION,
            routing_version=routing.VERSION,
            input_version=input_replay.VERSION,
            schedule=variable.VERSION,
            counter=demand.BATCH_COUNTER if case.calibrated else None,
            sources=[asdict(c) for c in sources],
            **asdict(case),
        )
    )
    print(f"stage=setup phase={phase} workers={case.workers} tables={series.total}", flush=True)
    with backing(case, series=series) as f:
        parent, child = Pipe()
        cmd = [
            sys.executable,
            "-BPu",
            "-m",
            "graph_supply.variable_gpu",
            phase,
            str(f.fileno()),
            str(child.fileno()),
        ]
        with parent, child, subprocess.Popen(cmd, pass_fds=(f.fileno(), child.fileno())) as proc:
            child.close()
            try:
                overlap = isinstance(case, Rolling)
                if not overlap:
                    if not parent.poll(120):
                        raise TimeoutError("variable warmup timed out")
                    _device(parent, emit)
                print(f"stage=training starting variable supply overlap={overlap}", flush=True)
                from . import host_memory

                stats = serve(
                    case,
                    f.fileno(),
                    parent,
                    deadline,
                    emit,
                    series=series,
                    wait_for_device=overlap,
                    monitor=host_memory.monitor(emit, proc.pid, phase),
                )
                if proc.wait(timeout=20):
                    raise RuntimeError("abnormal learner exit")
                emit(
                    dict(
                        section="live", status="complete", wall_s=time.monotonic() - begin, **stats
                    )
                )
                print(
                    f"stage=training mfu={stats['mfu']:.5f} wait={stats['wait_fraction']:.5f} "
                    f"tables={stats['tables']} peak_gib={stats['peak_gib']:.2f}",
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
                if proc.poll() is None:
                    proc.kill()

    if phase in ("holdC", "holdC2"):
        from . import capability

        capability.monitor(emit, deadline)


if __name__ == "__main__":
    with Connection(int(sys.argv[3])) as pipe:
        try:
            accelerator(sys.argv[1], int(sys.argv[2]), pipe)
        except Exception as exc:
            from contextlib import suppress

            with suppress(ConnectionError):
                pipe.send(("failure", f"{type(exc).__name__} {exc}"[:480]))
            raise
