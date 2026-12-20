"""Replay candidate Stage A windows with profiled and hypothetical update clocks.

All generator attempts come from a completed local CPU supply run. The GPU
cost model is fitted to warm groups in historical A100 measurements, with
each entire run held out in turn. No projected rate is a qualification.
"""

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from graph_supply import demand, observation

from . import contexts, queue_model, report, soak, worker_cost


def features(rows, width, count):
    """Terms for dispatch, rows, cells, row attention and example attention."""
    if not (64 <= rows <= 4096 and 1 <= width <= 512 and count >= 1):
        raise ValueError("outside Stage A shape")
    n = rows * count
    return (1, n / 1e5, n * width / 1e6, n * width**2 / 1e8, n * rows / 1e8)


def validate_fit(data):
    cold = 5

    def fit(keys):
        matrix = np.concatenate([data[name][cold:] for name in keys])
        coef, _, rank, _ = np.linalg.lstsq(matrix[:, :-1], matrix[:, -1], rcond=None)
        if rank != 5 or not np.isfinite(coef).all() or np.any(coef < 0):
            raise ValueError("invalid calibration fit")
        return coef

    if len(data) < 3 or any(
        t.ndim != 2
        or t.shape[1] != 6
        or len(t) <= cold
        or not np.isfinite(t).all()
        or np.any(t[:, -1] <= 0)
        for t in data.values()
    ):
        raise ValueError("invalid trial for timing fit")
    errors = []
    for name, trial in data.items():
        w = fit([k for k in data if k != name])
        observed = trial[:, -1]
        seconds = float(observed[cold:].sum())
        residual = trial[:, :-1] @ w - observed
        errors.append(
            dict(
                trial=name,
                warm_groups=len(trial) - cold,
                warm_s=seconds,
                error_pct=float(100 * residual[cold:].sum() / seconds),
                absolute_error_pct=float(100 * np.abs(residual[cold:]).sum() / seconds),
                cold_extra_s=float(np.maximum(-residual[:cold], 0).sum()),
            )
        )
    return errors, fit(list(data))


def ratios(local, gpu):
    """Match the first 10k unmasked positions and charge all recorded proposals."""
    if (
        not local
        or local.keys() != gpu.keys()
        or any(
            r["delivered"] != gpu[k]["delivered"]
            or r["delivered"] <= 0
            or not 0 < r["cpu_s"] < math.inf
            or not 0 < gpu[k]["service_s"] < math.inf
            for k, r in local.items()
        )
    ):
        raise ValueError("unmatched control costs")
    return {k: gpu[k]["service_s"] / r["cpu_s"] for k, r in local.items()}


def stress_floor(estimated, measured):
    if not (0 < estimated < math.inf and 0 < measured < math.inf):
        raise ValueError("invalid service time")
    return max(1.0, measured / estimated)


def service(row, weights):
    group = worker_cost.role(row)
    cost = row["cpu"] * weights[group]
    if not 0 <= cost < math.inf:
        raise ValueError("invalid replay service")
    # Keep only fields needed to schedule and validate a recorded attempt.
    return dict(
        wall=cost,
        status=row["status"],
        attempt=row["attempt"],
        origin=row.get("origin"),
        slot=row["slot"],
        reason=row.get("reason"),
    )


def calibrate(audit, paths, control, cycle):
    with (audit / "a100-packets.csv").open() as f:
        packets = {r["phase"]: r for r in csv.DictReader(f)}
    names = ("contextA", "contextA2", "linked")
    data = {}
    for path, name in zip(paths, names, strict=True):
        if contexts.digest(path) != packets[name]["measurements_sha256"]:
            raise ValueError("unrecognized historical A100 packet")
        samples = []
        with path.open() as f:
            for r in map(json.loads, f):
                if r["section"] == "update":
                    samples.append((*features(r["rows"], r["width"], r["count"]), r["train_s"]))
                if r["section"] == "live":
                    if len(samples) == 0 or not math.isclose(
                        sum(row[-1] for row in samples) + r["wait_s"], r["seconds"], rel_tol=0.005
                    ):
                        raise ValueError("incomplete learner interval")
                    data[name] = np.asarray(samples)
    errors, coeff = validate_fit(data)
    with (cycle / "cycle-controls.csv").open() as f:
        (unmasked,) = [r for r in csv.DictReader(f) if r["trial"] == "control"]
    if contexts.digest(control) != unmasked["sha256"]:
        raise ValueError("unmatched local control")
    with (audit / "linked-windows.csv").open() as f:
        first, second = csv.DictReader(f)
    end = int(first["groups"])
    with paths[-1].open() as f:
        remote = worker_cost.census(r for r in map(json.loads, f) if r.get("gid", end) < end)
    local = worker_cost.census(soak.stream(control))
    if (
        local["all"]["delivered"] != int(first["tables"])
        or int(first["tables"]) != 10000
        or end != len(soak.cycle("C128", 2, 96).groups)
        or len(data["linked"]) != end + int(second["groups"])
        or not math.isclose(
            remote["all"]["service_s"], float(first["proposal_wall_s"]), rel_tol=1e-8
        )
        or not math.isclose(local["all"]["cpu_s"], float(unmasked["cpu_s"]), rel_tol=1e-8)
    ):
        raise ValueError("incorrect control interval")
    weights = ratios(local, remote)
    scaling = [
        dict(
            group=k,
            delivered=local[k]["delivered"],
            local_cpu_s=local[k]["cpu_s"],
            gpu_worker_s=remote[k]["service_s"],
            ratio=v,
        )
        for k, v in sorted(weights.items())
    ]
    with (audit / "linked-summary.csv").open() as f:
        (gpu,) = csv.DictReader(f)
    return errors, coeff, weights, scaling, gpu


def build_traces(series, trace, weights, coefficients, gpu):
    with TemporaryDirectory() as work:
        soak.audit(series, trace, Path(work))
    turns = [defaultdict(dict) for _ in series.cases]
    for r in soak.stream(trace):
        if r["section"] in ("attempt", "extra-attempt"):
            calls = turns[series.index(r["gid"])][r["slot"]]
            if r["attempt"] in calls:
                raise ValueError("duplicate attempt")
            calls[r["attempt"]] = service(r, weights)
    base = 0
    for case, end, slots in zip(series.cases, series.ends, turns, strict=True):
        if len(slots) != case.count or any(
            sorted(row) != list(range(len(row)))
            or not any(r["status"] == "accepted" for r in row.values())
            for row in slots.values()
        ):
            raise ValueError("incomplete time series")
        groups = series.groups[base:end]
        prediction = [float(coefficients @ features(g.rows, g.width, len(g.slots))) for g in groups]
        yield queue_model.Trace(
            str(case.seed), case, groups, slots, prediction, dict(cold_s=float(gpu["cold_s"]))
        )
        base = end


def useful(trace, target):
    values = []
    case = trace.case
    for g in trace.groups:
        labels = {bool(case.role(s)[1]) for s in g.slots}
        if len(labels) != 1:
            raise ValueError("mixed specialists")
        flops = 3 * demand.batch_forward_flops(
            g.rows,
            g.width,
            demand.context_size(g.rows),
            labels.pop(),
            len(g.slots),
            case.schedule(g).balanced().options()["schedule"],
        )
        values.append(flops * 100 / (target * demand.PEAK))
    return values


def scenarios(traces, gpu):
    from dataclasses import replace

    reference = queue_model.Work(traces)
    effective = float(gpu["proposal_wall_s"]) * reference.count / int(gpu["tables"])
    base = stress_floor(reference.service, effective)
    policy = queue_model.Policy("wide", 96, 16, 64, 0, 96, prime=1200, release=True)
    for target in (0, 30, 50):
        if target:
            job = queue_model.Work([replace(t, gpu=useful(t, target)) for t in traces])
            options = [(61, 1.0)]
        else:
            job = reference
            options = [(n, t) for n in (41, 45, 49, 53, 61) for t in (1, 1.1, 1.2)]
        for n, t in options:
            run = job.estimate(policy, factor=base * t, workers=n, chain=1, prefill=True)
            if run.pop("live_wait_pct") is not None:
                raise ValueError("live wait unavailable on CPU")
            yield dict(
                measured=False,
                target_mfu_pct=target or None,
                additional_factor=t,
                tables=job.count,
                active_learner_s=job.gpu_total,
                min_worker_factor=base,
                **run,
            )


def run(audit, paths, control, cycle, trace, recipe, out, *, plan=None):
    checks, coef, weights, scaling, gpu = calibrate(audit, paths, control, cycle)
    if plan is not None:
        with plan.open() as f:
            windows = [json.loads(next(f)) for _ in range(3)]
        series = soak.validate(windows, 5, 96, recipe=recipe)
    else:
        series = soak.cycle(recipe, 2, 96)
    traces = list(build_traces(series, trace, weights, coef, gpu))
    if plan is not None:
        for record, t in zip(windows, traces, strict=True):
            if not math.isclose(sum(useful(t, 100)) * demand.PEAK, record["flops"], rel_tol=1e-12):
                raise ValueError("wrong planned training work")
    outcomes = list(scenarios(traces, gpu))
    out.mkdir(exist_ok=False, parents=True)
    receipt = dict(
        trace=contexts.digest(trace),
        recipe=recipe,
        groups=len(series.groups),
        plan=None if plan is None else contexts.digest(plan),
        control=contexts.digest(control),
        max_cold_extra_s=max(c["cold_extra_s"] for c in checks),
    )
    receipt.update(
        dict(
            zip(
                ("dispatch", "rows", "cells", "rows_width_squared", "rows_squared"),
                map(float, coef),
                strict=True,
            )
        )
    )
    report._write(out, "fit-receipt", [receipt])
    report._write(out, "group-errors", checks)
    report._write(out, "host-ratios", scaling)
    report._write(out, "window-queue", outcomes)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("audit", "control", "cycle", "trace", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--paths", type=Path, required=True, nargs=3)
    p.add_argument("--plan", type=Path)
    p.add_argument("--recipe", choices=("C128", observation.RECIPE), required=True)
    run(**vars(p.parse_args()))
