"""Paired CPU arithmetic checks on addressed proposals whose decisions varied across hosts."""

import hashlib
import json
from pathlib import Path

import torch

from . import graph, plan, variable, variable_pool

# One or more difficult admissions from every source in the packed24 / streamL replay.
CASES = (
    (7131, 3),
    (1528, 4),
    (8497, 4),
    (3015, 0),
    (5711, 1),
    (9403, 0),
    (9157, 4),
    (3102, 0),
    (3070, 0),
    (824, 0),
    (1937, 0),
    (4758, 2),
    (9350, 0),
    (5905, 5),
    (3609, 1),
    (8590, 0),
    (31, 0),
    (8550, 1),
    (683, 3),
    (4734, 0),
    (3386, 0),
    (6055, 0),
    (2903, 4),
    (5193, 0),
    (8315, 0),
    (2210, 6),
    (6367, 0),
    (751, 9),
    (5878, 1),
    (7572, 8),
    (3067, 33),
    (5014, 6),
    (9978, 20),
    (975, 9),
    (1637, 38),
)


def inputs():
    case = variable_pool.configuration("packed24")
    slots = {s: g for g in case.series() for s in g.slots}
    for slot, attempt in CASES:
        g = slots[slot]
        yield variable.issue(slot, g.rows, case.count, case.offset, attempt, None), g.width
    yield plan.Job(5053, "typed", 2, 4096, 1010109767), 512


def control():
    cases = list(inputs())
    for i, items in enumerate((cases, reversed(cases))):
        for job, width in items:
            value, r = plan.produce(job, width=width)
            sha = None
            if value is not None:
                h = hashlib.sha256()
                for x in (value.values, value.support, value.labels):
                    h.update(x.tobytes())
                h.update(repr((value.location, value.scale)).encode())
                sha = h.hexdigest()
            yield dict(
                address=job.address,
                group=job.group,
                classes=job.classes,
                test=i,
                disposition=r.get("reason", r["status"]),
                digest=sha,
                active=r.get("active"),
                min_class=r.get("min_class"),
                pvalue=r.get("pvalue"),
            )


def protocols(host):
    if host not in ("AVX2", "AVX512"):
        raise ValueError("the arithmetic control requires an x86 A100 host")
    aten = dict(ATEN_CPU_CAPABILITY="avx2")
    return dict(
        native={},
        aten=aten,
        fixed=dict(
            **aten,
            MKL_CBWR="AVX2",
            OPENBLAS_CORETYPE="HASWELL",
            NPY_DISABLE_CPU_FEATURES="X86_V4,AVX512_ICL,AVX512_SPR",
        ),
    )


def review(events, addresses):
    expected = [
        (iteration, address)
        for iteration, items in enumerate((addresses, reversed(addresses)))
        for address in items
    ]
    if [(r["test"], r["address"]) for r in events] != expected:
        raise ValueError("arithmetic control order changed")
    first = events[: len(addresses)]
    for a, b in zip(first, reversed(events[len(addresses) :]), strict=True):
        if not a["disposition"] or (a["disposition"] == "accepted") != (a["digest"] is not None):
            raise ValueError("invalid arithmetic control outcome")
        if dict(a, test=1) != b:
            raise ValueError("within-process repeat changed")
    return first


def monitor(emit, deadline):
    """Run after training. The diagnostic has a separate clock and no GPU access."""
    import os
    import subprocess
    import sys
    import time
    from concurrent.futures import ThreadPoolExecutor

    configs = protocols(torch.backends.cpu.get_cpu_capability())

    def check(mode):
        start = time.monotonic()
        timeout = min(deadline - start, 80)
        note = dict(section="arithmetic", mode=mode, config=configs[mode])
        if timeout < 25:
            return dict(**note, status="timeout", reason="too little diagnostic time")
        try:
            completed = subprocess.run(
                [sys.executable, "-BPu", "-m", "graph_supply.capability", "/packet/upstream"],
                timeout=timeout,
                check=True,
                stdout=subprocess.PIPE,
                text=True,
                env=dict(os.environ, CUDA_VISIBLE_DEVICES="", **configs[mode]),
            )
            parsed = json.loads(completed.stdout)
            return dict(**note, status="complete", seconds=time.monotonic() - start, **parsed)
        except (ValueError, subprocess.SubprocessError) as e:
            return dict(**note, status="error", reason=str(e)[:320])

    with ThreadPoolExecutor(max_workers=len(configs)) as workers:
        for record in workers.map(check, configs):
            emit(record)
            print(f"stage=arithmetic mode={record['mode']} status={record['status']}", flush=True)


def execute(root):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    graph.install(Path(root))
    result = dict(capability=torch.backends.cpu.get_cpu_capability(), events=list(control()))
    print(json.dumps(result, allow_nan=False), flush=True)


if __name__ == "__main__":
    import sys

    execute(sys.argv[1])
