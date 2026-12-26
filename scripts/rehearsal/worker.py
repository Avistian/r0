"""Live producers, a single BF16 learner and checkpoint publication without development scoring."""

import gzip
import json
import os
import shutil
import subprocess
import sys
import time
from contextlib import ExitStack, nullcontext, suppress
from dataclasses import replace
from multiprocessing import Pipe
from multiprocessing.connection import Connection
from pathlib import Path

import torch
from graph_supply import (
    a100,
    adaptive_audit,
    adaptive_draws,
    host_memory,
    stability,
    step_schedule,
    step_sweep,
    step_training,
    uniqueness,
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


def recipe_for(p):
    if budget.main_packet(p):
        from pretrain.engine import Campaign

        return Campaign(budget.require_campaign(p))
    if (
        p.get("arm", "control") != budget.ARM
        or budget.RISING
        and (p.get("protocol") != plan.VERSION or p.get("inventory") != plan.inventory(p["stage"]))
    ):
        raise ValueError("unrecognized rehearsal arm or inventory")
    return plan


def series_for(p, recipe=None):
    recipe = recipe or recipe_for(p)
    series = recipe.chain(p["stage"], p["cursor"], p["windows"], p["cores"])
    if recipe.PRODUCTION and series.total != p.get("tables"):
        raise ValueError("different production segment length")
    return adaptive_draws.attach(p, series)


def distinct_admission(packet):
    if not budget.main_packet(packet):
        return False
    from pretrain import plan as main

    return main.metered(packet)


def accelerator(packet, fd, pipe, committed, history_pipe=None):
    from torch._dynamo import config

    recipe = recipe_for(packet)
    series = series_for(packet, recipe)
    case = series.cases[0]
    notes = []
    device = a100.setup(
        lambda note: notes.append(dict(note, profile=recipe.PROFILE)), optimizer=recipe.OPTIMIZER
    )
    print(
        f"stage=training phase={case.stage} status=restoring cursor={packet['cursor']} "
        f"profile={recipe.PROFILE}",
        flush=True,
    )
    prepared = runtime.prepare(packet, device, recipe)
    windows = prepared[3]
    page_type = content.BoundedPages if recipe.BOUNDED else content.Pages
    guard = distinct_admission(packet)
    if guard != (history_pipe is not None) or (guard and not recipe.BOUNDED):
        raise ValueError("missing or unexpected feature-history channel")
    options = dict(claimed=True) if guard else {}
    with (
        page_type(case, fd, series=series, unique=prepared[-1], **options) as pages,
        uniqueness.history(history_pipe, prepared[-1]) if guard else nullcontext(),
        step_training.flash(),
        config.patch(recompile_limit=32),
    ):
        if not packet["cursor"]:
            print(
                f"stage=validation source=synthetic phase={case.stage} step=0 status=starting",
                flush=True,
            )
        session = runtime.Session(packet, prepared, pages, recipe, committed=committed)
        warm(windows, case, device, notes, boundary=not packet["cursor"])
        if recipe.PRODUCTION:
            from pretrain import score_guard

            score_guard.install(packet, windows)
        pipe.send(("ready", notes))
        if recipe.BOUNDED:
            session.prepare_batch = pages.prepare
        try:
            variable_gpu.consume(case, pages, pipe, device, windows, series=series, session=session)
        finally:
            if recipe.BOUNDED:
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
        self.focus = adaptive_audit.Census(series) if hasattr(series, "focus") else None

    def emit(self, r):
        section = r["section"]
        if self.focus is not None:
            self.focus.observe(r)
        if r.get("reason") == "duplicate_feature_matrix":
            print(
                f"stage=supply status=refused reason=duplicate_feature_matrix "
                f"section={section} gid={r['gid']} slot={r['slot']} address={r['address']} "
                f"attempt={r['attempt']} feature_key={r['feature_key']}",
                flush=True,
            )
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
                if self.focus is not None:
                    print(self.focus.line(), flush=True)
        elif section == "host-memory":
            print(progress.host(self.performance.case.stage, r), flush=True)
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
        measures = runtime.metrics(self.updates, self.series, self.performance.profile)
        if measures["flops"] != stats["flops"]:
            raise ValueError("inconsistent compute counter")
        if self.performance.profile == "paper":
            stats["segment_wait_fraction"] = stats.pop("wait_fraction")
            del stats["wait_passed"]
        return dict(
            **content.count(self.accepted[a] for a in addresses),
            training=measures,
            feeder=stats,
            **({"adaptive": self.focus.finish()} if self.focus is not None else {}),
        )


def run(packet):
    recipe = recipe_for(packet)
    run_live(packet, series_for(packet, recipe), "rehearsal.worker", profile=recipe.PROFILE)
    if recipe.PRODUCTION:
        from pretrain import handoff

        handoff.export(runtime.STORAGE, packet)


def run_live(packet, series, module, *, profile=plan.PROFILE):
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
        f"workers={case.workers} groups={len(series.groups)} profile={profile} "
        f"start_cursor={packet.get('cursor', 0)}",
        flush=True,
    )
    with (
        threadpool_limits(limits=1),
        gzip.open(job / "trace.jsonl.gz", "xt", compresslevel=1) as log,
        variable_pool.backing(case, series=series) as f,
        ExitStack() as channels,
    ):
        audit = Audit(log, series, profile)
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
        fds = [f.fileno(), child.fileno()]
        guard = distinct_admission(packet)
        if guard:
            query, reply = (channels.enter_context(c) for c in Pipe())
            fds.append(reply.fileno())
            cmd.append(str(reply.fileno()))
        with parent, child, subprocess.Popen(cmd, pass_fds=tuple(fds)) as proc:
            child.close()
            try:
                claims = None
                if guard:
                    reply.close()
                    claims = uniqueness.Claims(query, packet["stop_at"], packet["first"])
                    print(
                        f"stage=supply unique_history={packet['first']} "
                        "duplicate_policy=refuse_redraw",
                        flush=True,
                    )
                stats = variable_gpu.serve(
                    case,
                    f.fileno(),
                    parent,
                    packet["stop_at"],
                    audit.emit,
                    series=series,
                    wait_for_device=True,
                    monitor=audit.monitor(proc.pid),
                    profile=profile,
                    claims=claims,
                )
                if proc.wait(timeout=45):
                    raise RuntimeError("abnormal learner exit")
            finally:
                if proc.poll() is None:
                    proc.kill()
    result = audit.finish(stats)
    (job / "metrics.json").write_text(json.dumps(result, allow_nan=False))
    if budget.main_packet(packet):
        stats = result["training"]
        print(
            f"stage=segment_complete phase={case.stage} status=AWAITING_AUDIT "
            f"segment_tables={stats['tables']} optimizer_steps={stats['steps']} "
            f"tables_per_second={stats['tables_per_second']:.2f} "
            f"learner_mfu_pct={100 * stats['learner_mfu']:.3f} "
            f"wait_pct={100 * stats['wait']:.2f} peak_gib={stats['peak_gib']:.2f} "
            f"distinct_graphs={result['fits']} extra_draws={result['additional']} "
            f"equal={result['equal']} refused={audit.refusals} development=offline",
            flush=True,
        )
    else:
        print("stage=complete " + json.dumps(result, allow_nan=False), flush=True)


def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    packet = json.loads(Path(sys.argv[1]).read_bytes())
    if len(sys.argv) > 2:
        with Connection(int(sys.argv[3])) as pipe, ExitStack() as channels:
            try:
                query = None
                if len(sys.argv) == 5:
                    query = channels.enter_context(Connection(int(sys.argv[4])))
                with progress.heartbeat(packet) as committed:
                    accelerator(packet, int(sys.argv[2]), pipe, committed, query)
            except Exception as exc:
                with suppress(ConnectionError):
                    pipe.send(("failure", f"{type(exc).__name__} {exc}"[:480]))
                raise
    elif budget.main_packet(packet):
        run(packet)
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
