"""Measurements inside the single CPU-only container. No training or data mounts."""

import hashlib
import json
import os
import platform
import sys
import tarfile
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import sklearn
import torch
from mixture366.upstream import ARCHIVE

from . import equal, graph, parity, plan, profile
from .demand import ROWS
from .measure import isolate


def prepare(archive):
    if hashlib.sha256(archive.read_bytes()).hexdigest() != ARCHIVE:
        raise ValueError("unrecognized graph source")
    root = archive.with_name("upstream")
    root.mkdir()
    with tarfile.open(archive) as tar:
        for member in tar:
            if not member.isfile() or not member.name.endswith(".py"):
                continue
            path = Path(member.name)
            if path.parts[1:4] != ("src", "tabicl", "prior"):
                continue
            dest = root.joinpath(*path.parts[1:])
            if not dest.resolve().is_relative_to(root.resolve()):
                raise ValueError("invalid graph source member")
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(tar.extractfile(member).read())
    graph.install(root)


def pool_settings(pools):
    summary = [[pool["prefix"], pool["num_threads"]] for pool in pools]
    if not summary or any(n != 1 for _, n in summary):
        raise RuntimeError(f"expected a single thread per numerical library, got {summary}")
    return summary


def host():
    from threadpoolctl import threadpool_info

    cpuinfo = Path("/proc/cpuinfo").read_text().splitlines()
    model = next(
        (x.split(":", 1)[1].strip() for x in cpuinfo if x.startswith("model name")), "unknown"
    )
    resources = {}
    for name in ("cpu.max", "memory.max", "cpuset.cpus.effective", "memory.peak", "cpu.stat"):
        path = Path("/sys/fs/cgroup") / name
        if path.is_file():
            resources[name] = path.read_text().strip()
    return dict(
        cpu=model,
        platform=platform.machine(),
        affinity=len(os.sched_getaffinity(0)),
        python=platform.python_version(),
        torch=torch.__version__,
        numpy=np.__version__,
        sklearn=sklearn.__version__,
        threads=torch.get_num_threads(),
        pools=pool_settings(threadpool_info()),
        instruction_set=torch.backends.cpu.get_cpu_capability(),
        cuda=torch.version.cuda,
        resources=resources,
    )


def work(case):
    kind, args = case
    if kind == "matrix":
        return profile.measure(args)
    if kind == "parity":
        return parity.paired(args)
    if kind == "equal":
        return equal._measure(args)
    if kind == "proposal":
        _, stats = plan.produce(args)
        return dict(proposal=stats)
    raise ValueError("unknown CPU case")


def describe(case):
    kind, args = case
    if kind == "equal":
        return dict(version=equal.VERSION, **asdict(args))
    if kind == "proposal":
        version = equal.VERSION if args.group == "equal" else graph.VERSION
        return dict(version=version, **asdict(args))
    if kind == "parity":
        m, n, seed, i = args
        return dict(version=graph.VERSION, mechanism=m, rows=n, width=512, seed=seed, index=i)
    section, m, n, seed, optimized = args
    return dict(
        version=graph.VERSION,
        kind=section,
        mechanism=m,
        rows=n,
        width=512,
        seed=seed,
        optimized=optimized,
    )


def matrix(emit):
    # All requested heights, both isolated functions and whole forced-mechanism DAGs.
    # Place long cases early. The scheduler records a refused or timed-out case once.
    cases = [("matrix", spec) for spec in profile.cases(("kernel", "filter", "graph"), 4)]
    cases.extend(("equal", q) for q in equal.census())
    for i, n in enumerate(ROWS):
        source = plan.Plan(n, offset=100000 + i * 10000)
        cases.extend(("proposal", source.issue(j)) for j in range(200 if n == 4096 else 32))
    for i in range(4):
        for mechanism in (*graph.MECHANISMS, "default"):
            for n in ROWS if i == 0 else (4096,):
                cases.append(("parity", (mechanism, n, 71000000 + i, i)))
    cases.sort(key=lambda c: -describe(c)["rows"])
    start = last = time.monotonic()
    refusals = 0
    print(f"stage=profile start cases={len(cases)}", flush=True)
    for i, (case, row) in enumerate(isolate(work, cases, workers=30, timeout=300, memory=3840), 1):
        info = describe(case)
        emit(dict(section=case[0], **info, **row))
        refusals += row["status"] != "ok" or row.get("proposal", {}).get("status") == "refused"
        if i == 1 or time.monotonic() - last > 10 or i == len(cases):
            last = time.monotonic()
            print(
                f"stage=profile measured={i}/{len(cases)} non_ok={refusals} "
                f"elapsed={last - start:.2f}",
                flush=True,
            )


def main(phase, out):
    if torch.version.cuda is not None or any(Path("/dev").glob("nvidia[0-9]*")):
        raise RuntimeError("CPU container and CPU torch build required")
    from threadpoolctl import threadpool_limits

    torch.set_num_threads(1)
    prepare(Path("/packet/upstream.tar.gz"))
    torch.set_num_interop_threads(1)
    with threadpool_limits(limits=1), out.open("x") as f:

        def emit(row):
            print(json.dumps(row, allow_nan=False), file=f, flush=True)

        meta = host()
        print(
            f"stage=setup phase={phase} platform={meta['platform']} cpu={meta['cpu']} "
            f"affinity={meta['affinity']} torch={meta['torch']}",
            flush=True,
        )
        emit(dict(section="host", phase=phase, **meta))
        if phase == "profile":
            matrix(emit)
        elif phase in ("delivery", "sprint", "pace"):
            from . import delivery

            delivery.run(phase, emit)
        else:
            raise ValueError("unknown CPU measurement phase")
        emit(dict(section="end", **host()))


if __name__ == "__main__":
    main(sys.argv[1], Path(sys.argv[2]))
