"""Independently reopen the raw long-stage proposal receipts using their own resources."""

import hashlib
import sys
import tempfile
from pathlib import Path

from graph_supply_audit import later, report, soak


def check_trace(stage, mode, trace, *, measured, plan, matched):
    # A deliberately smaller worker count makes a stale allocation fail.
    chosen, _ = later.selected(plan, measured, stage, mode, 1, balanced=matched)
    series = soak.reference_series(chosen, trace)
    original = trace.with_name("cpu-supply.csv").read_bytes()
    with tempfile.TemporaryDirectory() as work:
        soak.audit(series, trace, Path(work))
        if (Path(work) / "cpu-supply.csv").read_bytes() != original:
            raise ValueError("reopened trace differs from its original summary")
    attempts = refused = scores = errors = fit_max = route_max = oob = 0
    for row in soak.stream(trace):
        if row["section"] not in ("attempt", "extra-attempt"):
            continue
        attempts += 1
        refused += row["status"] == "refused"
        if "fit_rows" in row:
            oob += 1
            fit_max = max(fit_max, row["fit_rows"])
        if "routing_rows" in row:
            route_max = max(route_max, row["routing_rows"])
            scores += int("signal" in row)
            errors += int("signal" not in row)
        if fit_max > 4096 or route_max > 2048:
            raise ValueError("oversized fit")
    if attempts != refused + series.total or not scores:
        raise ValueError("incomplete proposal coverage")
    return dict(
        stage=stage,
        mode=mode,
        balanced=matched,
        workers=series.cases[0].workers,
        pages=series.cases[0].pages,
        tables=series.total,
        attempts=attempts,
        refused=refused,
        fit_records=oob,
        max_fit_rows=fit_max,
        scores=scores,
        routing_refusals=errors,
        max_route_rows=route_max,
        summary_sha256=hashlib.sha256(original).hexdigest(),
    )


def study(plan, measured, out, *roots):
    if len(roots) not in (6, 12):
        raise ValueError("expected six paths per policy")
    results = []
    for i, folder in enumerate(roots):
        stage = "BC"[(i // 3) % 2]
        mode = ("initial", "heavy", "tail")[i % 3]
        result = check_trace(
            stage, mode, folder / "supply.jsonl.gz", plan=plan, measured=measured, matched=i >= 6
        )
        results.append(result)
        print(result, flush=True)
    out.mkdir(exist_ok=False)
    report._write(out, "routing-coverage", results)


if __name__ == "__main__":
    study(*map(Path, sys.argv[1:]))
