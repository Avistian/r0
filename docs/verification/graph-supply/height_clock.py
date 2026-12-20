"""Cross-check warmed A100 group times by height and project two alternate inventories.

The fit uses only three historic Stage A packets. Costs omit A setup, feeder
stalls and checkpoints. Neither alternative has been run on an accelerator.
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np
from graph_supply import demand
from graph_supply_audit import contexts, window_wait
from height_cost import check, grid, read, write
from high_stage import inventory, validate


def slices(audit, paths):
    packets = {r["phase"]: r for r in read(audit, "a100-packets")}
    features = {}
    heights = {}
    for name, file in zip(("contextA", "contextA2", "linked"), paths, strict=True):
        check(contexts.digest(file) == packets[name]["measurements_sha256"], "wrong packet")
        samples = []
        rows = []
        with file.open() as stream:
            for r in map(json.loads, stream):
                if r["section"] == "update":
                    samples.append(
                        (*window_wait.features(r["rows"], r["width"], r["count"]), r["train_s"])
                    )
                    rows.append(r["rows"])
        features[name] = np.asarray(samples)
        heights[name] = np.asarray(rows)
    baseline, coeff = window_wait.validate_fit(features)
    result = []
    for name, all_rows in features.items():
        others = np.vstack([m[5:] for k, m in features.items() if k != name])
        fit = np.linalg.lstsq(others[:, :5], others[:, 5], rcond=None)[0]
        for threshold in (64, 512, 1024, 2048, 3072):
            sub = all_rows[5:][heights[name][5:] >= threshold]
            check(len(sub) > 0, "no timing anchors")
            true = sub[:, 5]
            predicted = sub[:, :5] @ fit
            error = predicted - true
            duration = float(true.sum())
            result.append(
                dict(
                    trial=name,
                    minimum_rows=threshold,
                    groups=len(true),
                    warm_s=duration,
                    predicted_s=float(predicted.sum()),
                    error_pct=100 * float(error.sum()) / duration,
                    absolute_error_pct=100 * float(abs(error).sum()) / duration,
                )
            )
    for raw, held_out in zip(baseline, result[::5], strict=True):
        for k in ("warm_s", "error_pct", "absolute_error_pct"):
            check(math.isclose(raw[k], held_out[k], abs_tol=1e-8), "inconsistent held-out fit")
    return result, coeff


def estimate(tables, work, seconds, later):
    check(
        tables == 30000
        and 0 < seconds < math.inf
        and 0 < work <= seconds * demand.PEAK
        and 0 < later < 900,
        "invalid projected interval",
    )
    # Keep 56 CPU cores and 48 GiB, and reserve 10% at all stages.
    dollars = 49057200 * 0.00158716 / 0.90
    return dict(
        warm_mfu_pct=100 * work / (demand.PEAK * seconds),
        tables_s=tables / seconds,
        total_usd=later + dollars * seconds / tables,
        need_1250_tps=dollars / (1250 - later),
        need_900_tps=dollars / (900 - later),
    )


def run(audit, paths, mid, high, out):
    summary, coef = slices(audit, paths)
    later = next(iter(grid(audit)))["later_worker_usd"]
    rows = []
    for lower, declared in ((512, mid), (1024, high)):
        series, records = inventory(5, lower)
        validate(declared, records)
        work = sum(r["flops"] for r in records)
        design = np.asarray(
            [window_wait.features(g.rows, g.width, len(g.slots)) for g in series.groups]
        )
        predicted = design @ coef
        check((predicted > 0).all(), "invalid duration")
        seconds = float(predicted.sum())
        rows.append(
            dict(
                law=records[0]["law"],
                measured=False,
                declared=contexts.digest(declared / "high-plan.csv"),
                tables=series.total,
                groups=len(predicted),
                flops=work,
                seconds=seconds,
                later_usd=later,
                **estimate(series.total, work, seconds, later),
            )
        )
    out.mkdir(exist_ok=False)
    write(out, "tall-warm-errors", summary)
    write(out, "tall-warm-projection", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("audit", "mid", "high", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--paths", nargs=3, type=Path, required=True)
    run(**vars(p.parse_args()))
