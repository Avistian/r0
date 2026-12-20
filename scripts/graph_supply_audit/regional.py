"""Verify independent timing and parity evidence retained before a compiler failure."""

import math
import statistics
from collections import defaultdict

from graph_supply import gpu_budget, modal_a100, regional

from . import delivery, receipt, sweep
from .clocks import check
from .report import _write


def timings(traces):
    shape = regional.calls(4096, 512)
    check(len(shape) == len(traces), "missing attention clock")
    rows = []
    for trace, (name, (n, dims)) in zip(traces, shape.items(), strict=True):
        times = trace["times_s"]
        check(
            trace["case"] == name
            and tuple(trace["shape"]) == dims
            and trace["calls"] == n
            and len(times) == 12
            and all(0 < value < math.inf for value in times),
            "SDPA shape or timing",
        )
        rows.append(
            dict(
                case=name,
                groups=dims[0],
                queries=dims[1],
                keys=dims[2],
                head_width=dims[3],
                calls=n,
                mean_ms=1000 * statistics.mean(times),
                median_ms=1000 * statistics.median(times),
                total_ms=1000 * n * statistics.mean(times),
            )
        )
    return rows


def _verify(groups):
    check(
        delivery._one(groups, "device")["optimizer"] == gpu_budget.optimizer("regional"),
        "regional optimizer",
    )
    count = 0
    for head, c in zip((True, False), groups["compiled-precision"], strict=True):
        check(
            c["classification"] is head
            and all(
                0 <= c[k] < math.inf
                for k in ("loss_ref", "loss_test", "relative_gradients", "relative_predictions")
            ),
            "compiler precision",
        )
        count += 1
    check(count == 2, "two heads")
    result = delivery._one(groups, "capacity")
    check(
        result["address"] == 1010116515
        and result["status"] == "ok"
        and result["columns"] == 512
        and result["identical"]
        and result["passed"]
        and result["original"]
        and result["optimized"]
        and result["fit_rows"] == 3072,
        "outlier",
    )
    measurements = timings(groups["flash-clock"])
    return groups["compiled-precision"], result, measurements


def results(groups):
    """Verify a completed compiled diagnostic separately from online input checks."""
    from graph_supply import law_sweep

    from . import candidate
    from . import law_sweep as law_audit

    precision, capacity, clocks = _verify(groups)
    steps, summary, kernels = law_audit.results(groups, blocks=6)
    check(summary[0]["phase"] == "regional", "regional shapes")
    checkpoint = candidate.checkpoint(
        delivery._one(groups, "paired-checkpoint"), groups["proposal"]
    )
    records = {
        "regional-precision": precision,
        "regional-capacity": [capacity],
        "regional-sdpa": clocks,
        "regional-steps": steps,
        "regional-summary": summary,
        "regional-kernels": kernels,
        "regional-checkpoint": checkpoint,
    }
    if groups["repeat-skip"]:
        skip = delivery._one(groups, "repeat-skip")
        check(
            skip["reason"] and not groups["repeat-law"] and not groups["repeat-shape-update"],
            "contradictory repeated shapes",
        )
        records["regional-skip"] = [skip]
    else:
        total = delivery._one(groups, "repeat-law")
        check(total["phase"] == "regional", "regional repeat")
        records["regional-repeat"] = law_audit.intervals(
            law_sweep.workload(), groups["repeat-shape-update"], total
        )
        records["regional-repeat-summary"] = [total]
    return records


def rejected(root, out):
    info, events, _ = receipt.packet(
        root, "regional", gpu_budget, modal_a100.PAYLOAD, expected_exit=1
    )
    groups = defaultdict(list)
    for r in events:
        groups[r["section"]].append(r)
    check(len(groups["shape-update"]) == 2 and not groups["law"], "partial measurement")
    sweep.verify_dispatch(groups, blocks=6)
    _, result, measurements = _verify(groups)
    _write(out, "rejected-compile", [dict(status="REJECT", completed_groups=2, **info)])
    _write(out, "sdpa", measurements)
    _write(out, "compiled-precision", groups["compiled-precision"])
    _write(out, "quadratic-outlier", [result])
    print("isolated SDPA total ms", sum(r["total_ms"] for r in measurements))
    print("30% budget ms", 1000 * regional.budget_s(4096, 512))


def rejected_pair(root, out):
    info, events, _ = receipt.packet(
        root, "candidate", gpu_budget, modal_a100.PAYLOAD, expected_exit=1
    )
    draws = [r for r in events if r["section"] == "proposal"]
    check(
        [(r["address"], r["status"]) for r in draws]
        == [(1010116515, "accepted"), (1010109767, "refused")]
        and draws[1]["reason"] == "target_copy"
        and not any(r["section"] == "law" for r in events),
        "historical admission refusal",
    )
    _write(
        out,
        "rejected-pair",
        [
            dict(
                status="REJECT",
                completed_groups=0,
                address=draws[1]["address"],
                reason=draws[1]["reason"],
                **info,
            )
        ],
    )
