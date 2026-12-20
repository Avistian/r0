"""Audit graph-only windows at measured and paced target A100 demand.

The CPU experiment records attempts and group hashes. No projected rate is
a measured GPU result. Replay of a historical packet keeps real GPU times.
"""

import argparse
import csv
import json
import math
from collections import defaultdict
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

from graph_supply import demand
from graph_supply import variable_pool as pool

from graph_supply_audit import contexts, later, queue_model, report, soak, variable, window_wait

DEPTHS = (16, 24, 32, 48, 64, 96, 128)


def minimum_factor(control, service, count):
    if not (
        0 < service < math.inf
        and count > 0
        and control["tables"] > 0
        and 0 < control["proposal_wall_s"] < math.inf
    ):
        raise ValueError("invalid service clocks")
    return max(1, count * control["proposal_wall_s"] / (service * control["tables"]))


def proposals(rows, case, *, expected):
    slots = defaultdict(dict)
    for r in rows:
        slot = r["slot"]
        index = r["attempt"]
        if (
            case.stage not in ("B", "C")
            or slot not in expected
            or index in slots[slot]
            or not 0 <= r["wall"] < math.inf
            or "origin" in r
            or r["group"] != case.role(slot)[0]
            or r["family"] != "graph_scm"
            or r["group"] == "equal"
        ):
            raise ValueError("invalid long-stage proposal")
        slots[slot][index] = r
    if set(slots) != expected or any(
        sorted(s) != list(range(len(s)))
        or s[len(s) - 1]["status"] != "accepted"
        or any(s[j]["status"] != "refused" or not s[j].get("reason") for j in range(len(s) - 1))
        for s in slots.values()
    ):
        raise ValueError("incomplete long-stage sequence")
    return slots


def reference(audit, path, phase):
    case = pool.configuration(phase)
    with (audit / "a100-packets.csv").open() as f:
        (packet,) = [r for r in csv.DictReader(f) if r["phase"] == phase]
    if case.stage not in ("B", "C") or packet["measurements_sha256"] != contexts.digest(path):
        raise ValueError("unrecognized historical long-stage packet")
    events = defaultdict(list)
    with path.open() as f:
        for r in map(json.loads, f):
            events[r["section"]].append(r)
    rec = variable.results(phase, events)
    slots = proposals(events["attempt"], case, expected=set(range(case.count)))
    groups = case.series()
    history = {r["gid"]: r["train_s"] for r in events["update"]}
    gpu = [history[j] for j in range(len(groups))]
    if (
        events["extra-attempt"]
        or rec["reused"]
        or not math.isclose(sum(gpu), rec["compute_s"], rel_tol=0.005)
    ):
        raise ValueError("unexpected historical work")
    return rec, [queue_model.Trace(phase, case, groups, slots, gpu, events["live"][0])]


def replay(label, traces, actual, *, pages=None):
    stage = actual["stage"]
    known = label == "original"
    if pages is not None and (known or type(pages) is not int or pages not in DEPTHS):
        raise ValueError("invalid queue depth or altered historical replay")
    targets = (actual["mfu_pct"], 30, 50) if pages is None else (actual["mfu_pct"],)
    options = [(None, 1)] if known else [(u, s) for u in targets for s in (1, 1.2)]
    for target, extra in options:
        work = queue_model.Work(
            traces if known else [replace(t, gpu=window_wait.useful(t, target)) for t in traces]
        )
        case = work.case
        stretch = extra * minimum_factor(actual, work.service, work.count)
        result = work.estimate(
            queue_model.Policy("long", pages if pages is not None else case.pages),
            factor=stretch,
            workers=actual["workers"],
            prefill=True,
        )
        if not math.isclose(result["service_s"], work.service * stretch, rel_tol=1e-10):
            raise ValueError("lost proposals in graph-only queue")
        yield dict(
            stage=stage,
            workload=label,
            tables=work.count,
            groups=len(work.gpu),
            workers=actual["workers"],
            target_pct=target,
            service_stress=extra,
            service_multiplier=stretch,
            actual_wait_pct=result["live_wait_pct"] if known else None,
            service_s=result["service_s"],
            startup_s=result["startup_seconds"],
            learner_s=work.gpu_total,
            elapsed_s=result["modeled_s"],
            wait_pct=result["modeled_wait_pct"],
            boundary_s=result["boundary_wait_s"],
            worst_s=result["max_wait_s"],
            worker_capacity=result["ceiling"],
            demand=work.count / work.gpu_total,
            floor_pct=result["ideal_sustained_wait_floor_pct"],
            rate=result["modeled_tables_s"],
        )


def bound(wait, floor):
    """Allow one percent of elapsed time for unmodeled delays in each scenario."""
    if not (0 <= wait <= 100 and 0 <= floor <= 100):
        raise ValueError("invalid wait estimate")
    return 1 + 0.99 * max(wait, floor)


def sizes(rows):
    by = defaultdict(dict)
    keys = set()
    for r in rows:
        workers, name = r["workers"], r["workload"]
        if name in by[workers] or not 1 <= workers <= 60:
            raise ValueError("invalid workers or duplicate timing")
        keys.add(name)
        by[workers][name] = bound(r["wait_pct"], r["floor_pct"])
    result = []
    for workers, loss in sorted(by.items()):
        if loss.keys() != keys:
            raise ValueError("missing workload in worker comparison")
        worst = max(loss, key=loss.get)
        result.append(
            dict(
                workers=workers,
                cores=workers + 4,
                worst_trace=worst,
                bound_pct=loss[worst],
                viable=loss[worst] < 5,
            )
        )
    return result


def local(audit, layout, stage, mode, workers, src, actual, *, balanced=False):
    series, rows = later.selected(layout, audit, stage, mode, workers, balanced=balanced)
    path = src / "supply.jsonl.gz"
    turns = [[] for c in series.cases]
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        report._write(folder, "long-plan", rows)
        soak.audit(series, path, folder)
        for name in ("cpu-supply.csv", "long-plan.csv"):
            if contexts.digest(folder / name) != contexts.digest(src / name):
                raise ValueError("unmatched CPU delivery receipt")
    for r in soak.stream(path):
        if r["section"] == "attempt":
            soak.check_routing(r)
            turns[series.index(r["gid"])].append(r)
        if r["section"] == "extra-attempt":
            raise ValueError("unexpected speculative work")
    before = 0
    history = []
    for c, end, record, events in zip(series.cases, series.ends, rows, turns, strict=True):
        slots = proposals(events, c, expected=set(range(c.count)))
        trace = queue_model.Trace(
            str(c.seed), c, series.groups[before:end], slots, [], dict(cold_s=actual["cold_s"])
        )
        gpu = window_wait.useful(trace, actual["mfu_pct"])
        if not math.isclose(
            sum(gpu) * actual["mfu_pct"] * 0.01 * demand.PEAK, record["flops"], rel_tol=1e-12
        ):
            raise ValueError("changed model work")
        history.append(replace(trace, gpu=gpu))
        before = end
    return history


def preferred(rows):
    """Report the fewest viable workers, or expose the lowest unsuccessful wait."""
    if not rows:
        raise ValueError("empty comparison")
    passing = [r for r in rows if r["viable"]]
    if passing:
        return min(passing, key=lambda r: r["workers"])
    return min(rows, key=lambda r: r["bound_pct"])


def grid(study, actual, *, pages=16):
    if type(pages) is not int or pages not in DEPTHS:
        raise ValueError("invalid queue depth")
    if not study:
        raise ValueError("empty comparison")
    case = pool.configuration(actual["phase"])
    supported = pool.supports_pages(case, pages)
    result = []
    for target in (30, 50):
        for label, traces in study.items():
            task = queue_model.Work([replace(t, gpu=window_wait.useful(t, target)) for t in traces])
            base = minimum_factor(actual, task.service, task.count)
            for extra in (1, 1.2):
                # Reserve four more physical cores for packing and training.
                for n in range(actual["workers"], 61, 4):
                    timed = task.estimate(
                        queue_model.Policy("long", pages),
                        factor=base * extra,
                        workers=n,
                        prefill=True,
                    )
                    result.append(
                        dict(
                            workload=label,
                            workers=n,
                            service_stress=extra,
                            target_pct=target,
                            wait_pct=timed["modeled_wait_pct"],
                            floor_pct=timed["ideal_sustained_wait_floor_pct"],
                        )
                    )
    for target in (30, 50):
        for extra in (1, 1.2):
            subset = [
                r for r in result if r["target_pct"] == target and r["service_stress"] == extra
            ]
            for fields in sizes(subset):
                passes = fields.pop("viable")
                yield dict(
                    stage=actual["stage"],
                    target_pct=target,
                    service_stress=extra,
                    workloads=len(study),
                    pages=pages,
                    buffer_gib=pages * case.page_bytes / (1 << 30),
                    supported=supported,
                    wait_pass=passes,
                    viable=supported and passes,
                    **fields,
                )


def run(
    audit, layout, out, reference_path, phase, workers, initial, heavy, tail, *, balanced=False
):
    actual, control = reference(audit, reference_path, phase)
    stage = actual["stage"]
    clocks = list(replay("original", control, actual))
    inputs = [dict(workload="measured", sha256=contexts.digest(reference_path), balance="natural")]
    balance = pool.BalancedTall.balance_version if balanced else "natural"
    trials = {"measured": control}
    for mode, src in (("initial", initial), ("heavy", heavy), ("tail", tail)):
        trials[mode] = local(audit, layout, stage, mode, workers, src, actual, balanced=balanced)
        inputs.append(
            dict(workload=mode, sha256=contexts.digest(src / "supply.jsonl.gz"), balance=balance)
        )
    for mode, traces in trials.items():
        clocks.extend(replay(mode, traces, actual))
    results = list(grid(trials, actual))
    choices = []
    depths = []
    case = pool.configuration(phase)
    for pages in DEPTHS:
        # Preserve the measured worker count here, separate from the 30/50% sizing search.
        for label, traces in trials.items():
            for row in replay(label, traces, actual, pages=pages):
                depths.append(
                    dict(
                        pages=pages,
                        supported=pool.supports_pages(case, pages),
                        buffer_gib=pages * case.page_bytes / (1 << 30),
                        **row,
                    )
                )
        rows = results if pages == 16 else list(grid(trials, actual, pages=pages))
        for target in (30, 50):
            for stress in (1, 1.2):
                choices.append(
                    preferred(
                        [
                            r
                            for r in rows
                            if r["target_pct"] == target and r["service_stress"] == stress
                        ]
                    )
                )
    out.mkdir(exist_ok=False, parents=True)
    report._write(out, "long-wait", clocks)
    report._write(out, "long-sizing", results)
    report._write(out, "long-depth", depths)
    report._write(out, "long-buffer", choices)
    report._write(out, "long-inputs", inputs)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("audit", "layout", "out", "reference-path", "initial", "heavy", "tail"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--phase", choices=("long25", "long60"), required=True)
    p.add_argument("--workers", type=int, required=True)
    p.add_argument("--balanced", action="store_true")
    run(**vars(p.parse_args()))
