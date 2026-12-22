"""Live producers, a single BF16 learner and checkpoint publication without development scoring."""

import gzip
import json
import os
import shutil
import subprocess
import sys
import time
from contextlib import suppress
from dataclasses import replace
from multiprocessing import Pipe
from multiprocessing.connection import Connection
from pathlib import Path

import torch
from graph_supply import (
    a100,
    host_memory,
    stability,
    step_schedule,
    step_sweep,
    step_training,
    variable,
    variable_gpu,
    variable_pool,
    worker,
)

from . import budget, content, plan, progress, runtime


def qualify(engine, shape, device, head):
    """Use no optimizer step or source slot for a qualification pass."""
    batch = step_sweep._resident(shape, head, device)
    engine.optimizer.zero_grad(set_to_none=True)
    torch.cuda.reset_peak_memory_stats()
    began = time.monotonic()
    value = engine.objective(batch, **shape.options())
    value.backward()
    if not bool(torch.isfinite(value)):
        raise ValueError("nonfinite boundary loss")
    norm = torch.nn.utils.clip_grad_norm_(
        engine.net.parameters(), engine.clip, error_if_nonfinite=True
    )
    torch.cuda.synchronize()
    stats = a100.memory()
    engine.optimizer.zero_grad(set_to_none=True)
    if stats["peak_gib"] > 72:
        raise stability.Stop("qualification peak above 72 GiB")
    return dict(
        section="qualification",
        classification=head,
        rows=shape.rows,
        width=shape.width,
        batch=shape.batch,
        grad_norm=float(norm),
        seconds=time.monotonic() - began,
        **stats,
    )


def warm(windows, case, device, notes, *, boundary):
    from torch.profiler import ProfilerActivity, profile

    warmup = replace(step_schedule.select(313, 36), batch=4)
    for k, w in windows.items():
        started = time.monotonic()
        compiled = step_training.compile_rows(w.trainer.net)
        print(f"stage=training compiling head={k} blocks={compiled}", flush=True)
        qualify(w.trainer, warmup, device, k)
        with profile(activities=[ProfilerActivity.CPU]) as trace:
            qualify(w.trainer, warmup, device, k)
        keys = {
            r.key: r.count
            for r in trace.key_averages()
            if "attention" in r.key or "CompiledFunction" in r.key
        }
        step_training.verify_attention(keys)
        notes.append(
            dict(
                section="dispatch",
                classification=k,
                compiled=compiled,
                keys=keys,
                seconds=time.monotonic() - started,
            )
        )
        print(
            f"stage=verification flash=True compiled_blocks={compiled} "
            f"seconds={time.monotonic() - started:.3f}",
            flush=True,
        )
        if boundary:
            n = stability.STAGES[case.stage][0]
            group = variable.Group(n, 512, tuple(range(case.capacity(n, 512))))
            shape = case.schedule(group).balanced()
            row = qualify(w.trainer, shape, device, k)
            notes.append(row)
            print(f"stage=qualification {json.dumps(row)}", flush=True)
    torch.cuda.empty_cache()


def series_for(p):
    if (
        p.get("arm", "control") != budget.ARM
        or budget.RISING
        and (p.get("protocol") != plan.VERSION or p.get("inventory") != plan.inventory(p["stage"]))
    ):
        raise ValueError("unrecognized rehearsal arm or inventory")
    return plan.chain(p["stage"], p["cursor"], p["windows"], p["cores"])


def accelerator(packet, fd, pipe):
    from torch._dynamo import config

    series = series_for(packet)
    case = series.cases[0]
    notes = []
    device = a100.setup(
        lambda note: notes.append(dict(note, profile=plan.PROFILE)), optimizer=plan.OPTIMIZER
    )
    prepared = runtime.prepare(packet, device)
    windows = prepared[3]
    page_type = content.BoundedPages if budget.RISING else content.Pages
    with (
        page_type(case, fd, series=series, unique=prepared[-1]) as pages,
        step_training.flash(),
        config.patch(recompile_limit=32),
    ):
        session = runtime.Session(packet, prepared, pages)
        warm(windows, case, device, notes, boundary=not packet["cursor"])
        pipe.send(("ready", notes))
        if budget.RISING:
            session.prepare_batch = pages.prepare
        try:
            variable_gpu.consume(case, pages, pipe, device, windows, series=series, session=session)
        finally:
            if budget.RISING:
                folder = runtime.STORAGE / packet["job"]
                proof = pages.worst.save(folder)
                if proof:
                    (folder / "tail.json").write_text(json.dumps(proof, allow_nan=False))
        if session.cursor != packet["cursor"] + series.total or pages.pending:
            raise ValueError("incomplete learner consumption")


class Audit:
    def __init__(self, out, series, profile=plan.PROFILE):
        self.out = out
        self.series = series
        self.performance = progress.Performance(series, profile)
        self.updates = []
        self.accepted = {}
        self.last = time.monotonic()
        self.start = self.last
        self.refusals = 0

    def emit(self, r):
        section = r["section"]
        if section in ("attempt", "extra-attempt", "pending-attempt"):
            if section == "attempt":
                if r["status"] == "accepted":
                    self.accepted[r["address"]] = r
                else:
                    self.refusals += 1
                now = time.monotonic()
                if now - self.last >= 15:
                    print(
                        f"stage=supply accepted={len(self.accepted)} refused={self.refusals} "
                        f"tables_per_second={len(self.accepted) / (now - self.start):.3f}",
                        flush=True,
                    )
                    self.last = now
        elif section == "update":
            self.updates.append(r)
            if "progress" in r and (line := self.performance.update(r)):
                print(line, flush=True)
        elif section == "cold":
            print(
                f"stage=learner ready={r['ready_tables']} startup_s={r['seconds']:.3f}", flush=True
            )
        self.out.write(json.dumps(r, allow_nan=False, separators=(",", ":")) + "\n")

    def monitor(self, pid):
        previous = None

        def report(step, workers, clock, *, final=False):
            nonlocal previous
            if previous is None or final or clock - previous >= 30:
                previous = clock
                pids = [os.getpid(), pid, *(p.pid for _, p in workers.values())]
                self.emit(host_memory.snapshot(step, pids, budget.RAM << 30))

        return report

    def finish(self, stats):
        addresses = [a for r in self.updates for a in r["addresses"]]
        if (
            len(addresses) != self.series.total
            or set(addresses) != self.accepted.keys()
            or not all(r["pinned"] for r in self.updates)
        ):
            raise ValueError("incomplete delivery")
        measures = runtime.metrics(self.updates, self.series)
        if measures["flops"] != stats["flops"]:
            raise ValueError("inconsistent compute counter")
        return dict(
            **content.count(self.accepted[a] for a in addresses), training=measures, feeder=stats
        )


def run(packet):
    run_live(packet, series_for(packet), "rehearsal.worker")


def run_live(packet, series, module):
    """Use one identical farm, measurement and process lifecycle for timing checks."""
    from threadpoolctl import threadpool_limits

    case = series.cases[0]
    job = runtime.STORAGE / packet["job"]
    job.mkdir()
    worker.prepare(Path("/packet/upstream.tar.gz"))
    if torch.cuda.is_initialized():
        raise ValueError("unexpected CUDA in supervisor")
    print(
        f"stage=supply phase={case.stage} tables={series.total} "
        f"workers={case.workers} groups={len(series.groups)}",
        flush=True,
    )
    with (
        threadpool_limits(limits=1),
        gzip.open(job / "trace.jsonl.gz", "xt", compresslevel=1) as log,
        variable_pool.backing(case, series=series) as f,
    ):
        audit = Audit(log, series)
        audit.emit(dict(section="host", **worker.host()))
        parent, child = Pipe()
        cmd = [
            sys.executable,
            "-BPu",
            "-m",
            module,
            sys.argv[1],
            str(f.fileno()),
            str(child.fileno()),
        ]
        with parent, child, subprocess.Popen(cmd, pass_fds=(f.fileno(), child.fileno())) as proc:
            child.close()
            try:
                stats = variable_gpu.serve(
                    case,
                    f.fileno(),
                    parent,
                    packet["stop_at"],
                    audit.emit,
                    series=series,
                    wait_for_device=True,
                    monitor=audit.monitor(proc.pid),
                    profile=plan.PROFILE,
                )
                if proc.wait(timeout=45):
                    raise RuntimeError("abnormal learner exit")
            finally:
                if proc.poll() is None:
                    proc.kill()
    result = audit.finish(stats)
    (job / "metrics.json").write_text(json.dumps(result, allow_nan=False))
    print("stage=complete " + json.dumps(result, allow_nan=False), flush=True)


def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    packet = json.loads(Path(sys.argv[1]).read_bytes())
    if len(sys.argv) > 2:
        with Connection(int(sys.argv[3])) as pipe:
            try:
                accelerator(packet, int(sys.argv[2]), pipe)
            except Exception as exc:
                with suppress(ConnectionError):
                    pipe.send(("failure", f"{type(exc).__name__} {exc}"[:480]))
                raise
    else:
        try:
            run(packet)
        finally:
            job = runtime.STORAGE / packet["job"]
            folder = runtime.WORK / packet["stage"]
            for name in ("events.jsonl", "reviews/index.json"):
                if (folder / name).is_file():
                    shutil.copyfile(folder / name, job / Path(name).name)


if __name__ == "__main__":
    main()
