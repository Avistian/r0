"""One measurement clock for each question about throughput and learner wait."""

import gzip
import json
import math
import re
from collections import Counter, defaultdict

from graph_supply import demand, stability, step_training

from . import audit, delivery, plan, sizes


class Service:
    def __init__(self):
        self.by = defaultdict(Counter)
        self.reasons = Counter()
        self.reason_cpu = Counter()
        self.extra = Counter()

    def add(self, r):
        cpu = r["cpu"]
        wall = r["wall"]
        if not (0 <= cpu < math.inf and 0 <= wall < math.inf):
            raise ValueError("invalid producer service")
        if r["section"] != "attempt":
            self.extra.update(dict(speculative=1, wasted_cpu_s=cpu, wasted_wall_s=wall))
            return
        group = self.by[r["group"]]
        group.update(dict(cpu_s=cpu, worker_s=wall))
        if r["status"] == "accepted":
            group["accepted"] += 1
        elif r["status"] == "refused":
            group.update(dict(refused=1, refused_cpu_s=cpu, refused_wall_s=wall))
            reason = r["reason"]
            if re.fullmatch(r"nonfinite graph rows [0-9]+\.\.[0-9]+", reason):
                # Full slab ranges stay in the individual attempt receipts.
                reason = "nonfinite graph rows"
            self.reasons[reason] += 1
            self.reason_cpu[reason] += cpu
        else:
            raise ValueError("unknown attempt")

    def stats(self):
        combined = Counter()
        for row in self.by.values():
            combined.update(row)
        return dict(
            **combined,
            **self.extra,
            reasons=self.reasons,
            reason_cpu=self.reason_cpu,
            by_group=self.by,
        )


def utilization(rows, flops, seconds):
    """Report three independent denominators. A fast active step need not be cheap."""
    h = audit.hardware(rows, flops)
    if seconds < sum(r["train_s"] + r["wait_s"] for r in rows):
        raise ValueError("worker elapsed time excludes active work")
    peak = h["max_allocated_gib"]
    return dict(
        **h,
        active_s=h["model_s"] + h["wait_s"],
        transfer_s=h["wait_s"] - h["queue_s"],
        worker_s=seconds,
        worker_mfu=flops / demand.PEAK / seconds,
        worker_tps=h["tables"] / seconds,
        min_batch=min(r["count"] for r in rows),
        max_batch=max(r["count"] for r in rows),
        max_rows=max(r["rows"] for r in rows),
        max_width=max(r["width"] for r in rows),
        min_rows=min(r["rows"] for r in rows),
        min_width=min(r["width"] for r in rows),
        queue_blocked=sum(r["input_s"] > 0 for r in rows),
        no_queue_stalls=not h["queue_s"],
        safe_memory=peak <= 72,
        reached_fill_band=65 <= peak <= 72,
        learner_wait_pass=h["wait_fraction"] < 0.05,
        mfu_pass=h["active_mfu"] >= 0.30,
    )


def dispatch(summary):
    setup = [r for r in summary["detail"] if r["section"] == "device"]
    proof = [r for r in summary["detail"] if r["section"] == "dispatch"]
    if len(setup) != 1 or len(proof) != 2 or {r["classification"] for r in proof} != {True, False}:
        raise ValueError("missing device evidence")
    d = setup[0]
    if (
        d["profile"] != plan.PROFILE
        or d["precision"] != "bf16"
        or d["count"] != 1
        or d["optimizer"] != plan.OPTIMIZER
        or "A100" not in d["gpu"]
        or d["peak"] != demand.PEAK
    ):
        raise ValueError("unapproved device or precision")
    for record in proof:
        step_training.verify_attention(record["keys"])
        if not record["compiled"]:
            raise ValueError("missing compiled block")
    check = [r for r in summary["detail"] if r["section"] == "qualification"]
    if summary["start"]:
        if check:
            raise ValueError("unexpected additional qualification")
    else:
        n = stability.STAGES[summary["stage"]][0]
        if (
            len(check) != 2
            or {r["classification"] for r in check} != {True, False}
            or any(
                (r["rows"], r["width"]) != (n, 512)
                or not 0 < r["peak_gib"] <= 72
                or not math.isfinite(r["grad_norm"])
                for r in check
            )
        ):
            raise ValueError("missing or failed full-shape qualification")
    return check


def measured_windows(stage, updates, lengths):
    """Measure the actual input trajectory, including a partial series of whole windows."""
    result = []
    i = 0
    start = 0
    for target in lengths:
        if i == len(updates):
            break
        first = i
        n = rows = width = cells = 0
        while n < target and i < len(updates):
            r = updates[i]
            n += r["count"]
            rows += r["rows"] * r["count"]
            width += r["width"] * r["count"]
            cells += r["rows"] * r["width"] * r["count"]
            i += 1
        if n != target or n <= 0:
            raise ValueError("unmatched measurement window")
        group = updates[first:i]
        wait = sum(x["wait_s"] for x in group)
        active = wait + sum(x["model_s"] for x in group)
        result.append(
            dict(
                stage=stage,
                start=start,
                end=start + n,
                tables=n,
                batches=i - first,
                mean_rows=rows / n,
                mean_width=width / n,
                mean_cells=cells / n,
                active_s=active,
                wait_fraction=wait / active,
                peak_gib=max(x["peak_gib"] for x in group),
                fill_fraction=sum(65 <= x["peak_gib"] <= 72 for x in group) / len(group),
            )
        )
        start += n
    if i != len(updates) or not result:
        raise ValueError("unexpected measurement window")
    return result


def stage(root, jobs):
    service = Service()
    records = []
    shapes = []
    flops = 0
    seconds = 0.0
    cold = 0.0
    totals = Counter()
    counts = Counter()
    draws = Counter()
    tasks = Counter()
    cores = set()
    stages = {j["stage"] for j in jobs}
    if len(stages) != 1:
        raise ValueError("choose a single stage")
    name = stages.pop()
    for j in jobs:
        path = root / j["job"]
        shapes.extend(dispatch(j))
        packet, _ = audit.stored(path)
        cores.add(packet["cores"])
        for k in ("refusals", "categorical"):
            totals[k] += j[k]
        totals.update(j["shapes"])
        counts.update({k: v for k, v in j["counts"].items() if k != "draws"})
        tasks.update(j["tasks"])
        draws.update({str(k): v for k, v in j["counts"]["draws"].items()})
        flops += j["hardware"]["flops"]
        seconds += j["seconds"]
        cold += sum(r["seconds"] for r in j["detail"] if r["section"] == "cold")
        with gzip.open(path / "trace.jsonl.gz", "rb") as stream:
            for line in stream:
                item = json.loads(line)
                if item["section"].endswith("attempt"):
                    service.add(item)
                elif item["section"] == "update":
                    records.append(item)
    hardware = utilization(records, flops, seconds)
    dimensions, cells = sizes.summarize(name, records)
    for k in ("over_4096", "over_25000", "width_512"):
        if totals[k] != dimensions[k]:
            raise ValueError("stage shape totals differ from the input audit")
    work = service.stats()
    if (
        len(cores) != 1
        or hardware["tables"] != work["accepted"]
        or work["refused"] != totals["refusals"]
        or hardware["tables"] != sum(counts.values())
        or counts["fits"] != sum(draws.values())
        or counts["additional"] != sum((int(k) - 1) * v for k, v in draws.items())
    ):
        raise ValueError("inconsistent stage receipts")
    workers = cores.pop() - (3 if name == "A" else 4)
    floor = delivery.supply(work["cpu_s"], workers, hardware["model_s"], hardware["tables"])
    return dict(
        stage=name,
        jobs=len(jobs),
        workers=workers,
        **totals,
        **counts,
        draws=draws,
        tasks=tasks,
        optimizer_steps=sum(r["stepped"] for r in records),
        loss_spikes=sum(bool(r.get("loss_spike")) for r in records),
        grad_spikes=sum(bool(r.get("gradient_spike")) for r in records),
        max_gradient=max(r["grad_norm"] for r in records if r["stepped"]),
        max_loss=max(r["loss"] for r in records),
        hardware=hardware,
        dimensions=dimensions,
        windows=measured_windows(name, records, [w.count for w in plan.selected(name)]),
        cells=cells,
        startup_s=cold,
        max_host_gib=max(j["max_host_gib"] for j in jobs),
        qualification=shapes,
        service=work,
        ideal_supply=floor,
    )
