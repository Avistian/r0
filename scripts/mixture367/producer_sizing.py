"""Offline sensitivity analysis for the six-size #367 catalog. Never starts workers."""

import argparse
import csv
import hashlib
import heapq
import io
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import median

HISTORY = Path(__file__).resolve().parents[2] / "docs/verification/issue33/production"
WORKERS = (1, 2, 4, 8, 16)


def checked(path, sha):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != sha:
        raise ValueError(f"changed evidence: {path.name}")
    return raw.decode()


def calibration():
    raw = checked(
        HISTORY / "training.csv", "aba15843ca95926d5be05e4240597e4f6bc3df2d7e4a58d4141ad7dd22cf12c0"
    )
    rows = list(csv.DictReader(raw.splitlines()))

    def measured(n, packet, policy, key):
        group = [
            r for r in rows if (int(r["workers"]), r["packet"], r["policy"]) == (n, packet, policy)
        ]
        if sorted(int(r["repeat"]) for r in group) != [1, 2, 3]:
            raise ValueError("incomplete historical calibration")
        return median(float(r[key]) for r in group)

    base = measured(1, "scaling", "ordered", "datasets_s")
    result = []
    for n in WORKERS:
        rate = measured(n, "scaling", "ordered", "datasets_s")
        result.append(
            dict(
                workers=n,
                ordered_datasets_s=rate,
                ordered_wait_pct=measured(n, "scaling", "ordered", "wait_pct"),
                ready_first_datasets_s=measured(n, "batching", "ready-first", "datasets_s")
                if n >= 8
                else None,
                ready_first_wait_pct=measured(n, "batching", "ready-first", "wait_pct")
                if n >= 8
                else None,
                speedup_proxy=min(n, rate / base),
            )
        )
    return result


SIZES = ((4096, 256), (4096, 512), (10240, 512), (25000, 512), (60000, 256), (60000, 512))


def summarize(rows, n, f, mode):
    elapsed = []
    attempted = []
    rss = []
    refused = 0
    groups = set()
    blocked = []
    for row in rows:
        status = row[mode + "_status"]
        attempted.append(float(row[mode + "_process_s"]))
        rss.append(int(row[mode + "_peak_rss_bytes"]))
        if status in ("ADMITTED", "COMPLETED"):
            if int(row.get(mode + "_active", f)) != f:
                raise ValueError("completed table width mismatch")
            elapsed.append(float(row[mode + "_table_s"]))
            groups.add(row["family"].split("/")[0].removeprefix("fitted-"))
        else:
            refused += int(status == "REFUSED")
            blocked.append(f"{row['family']}={status}")
    if not rows or any(not math.isfinite(x) or x <= 0 for x in elapsed + attempted + rss):
        raise ValueError("invalid or empty observation")
    return dict(
        rows=n,
        features=f,
        limits=mode,
        status="HOLD" if blocked else "SCENARIO_ONLY",
        requested=len(rows),
        admitted=len(elapsed),
        groups=len(groups),
        refused=refused,
        other=len(blocked) - refused,
        blocked=" ".join(blocked),
        cold_seconds=math.fsum(attempted),
        cold_yield=len(elapsed) / math.fsum(attempted),
        warm_seconds=math.fsum(elapsed),
        warm_rate=len(elapsed) / math.fsum(elapsed) if elapsed else None,
        slowest_s=max(elapsed, default=None),
        peak_rss_bytes=max(rss),
    )


def census(root, pin, families=()):
    manifest = checked(root / "SHA256SUMS", pin)
    pairs = [line.split(maxsplit=1) for line in manifest.splitlines()]
    hashes = {name: h for h, name in pairs}
    if len(hashes) != len(pairs):
        raise ValueError("duplicate digest")
    result = []
    catalog = None
    for n, f in SIZES:
        name = f"{n}x{f}.csv"
        raw = checked(root / name, hashes[name])
        records = [
            r for r in csv.DictReader(io.StringIO(raw)) if r.get("probe", "catalog") == "catalog"
        ]
        names = {r["family"] for r in records}
        if (
            len(records) != 48
            or len(names) != 48
            or (catalog is not None and names != catalog)
            or not set(families) <= names
            or len(set(families)) != len(families)
            or any((int(r.get("rows", n)), int(r.get("features", f))) != (n, f) for r in records)
        ):
            raise ValueError("catalog identity mismatch")
        catalog = names
        selected = [r for r in records if not families or r["family"] in families]
        for mode in ("default", "production"):
            result.append(summarize(selected, n, f, mode))
    return result


@dataclass(frozen=True)
class Settings:
    datasets: int = 10000
    batch: int = 4
    prefetch: int = 2
    stall: float = 2
    demand: float = 3
    read_mib_s: float = 320
    write_mib_s: float = 256
    concurrent_fraction: float = 0.8
    host_gib: float = 64
    disk_gib: float = 512
    cpu_hour: float = 3.312
    gpu_hour: float = 6.0012
    storage_gib_hour: float = 0.000125

    def __post_init__(self):
        if (
            any(type(x) is not int or x <= 0 for x in (self.datasets, self.batch, self.prefetch))
            or self.datasets % self.batch
            or self.concurrent_fraction > 1
            or any(
                not math.isfinite(x) or x <= 0
                for x in (
                    self.read_mib_s,
                    self.write_mib_s,
                    self.host_gib,
                    self.disk_gib,
                    self.demand,
                    self.concurrent_fraction,
                )
            )
            or any(
                not math.isfinite(x) or x < 0
                for x in (self.stall, self.cpu_hour, self.gpu_hour, self.storage_gib_hour)
            )
        ):
            raise ValueError("invalid supply settings")


def project(stats, s):
    from r0.modules.delivery import (
        ProductionSupplyBudget,
        ProductionSupplyRates,
        plan_production_supply,
    )

    rows, f = stats["rows"], stats["features"]
    table = 9 * rows * f + 128 * rows + 512 * f + 8192
    read = s.read_mib_s * 2**20 / table
    write = s.write_mib_s * 2**20 / table
    host = int(s.host_gib * 2**30)
    demand = ProductionSupplyBudget(
        datasets=s.datasets,
        batch_datasets=s.batch,
        prefetch_batches=s.prefetch,
        stall_seconds=s.stall,
        storage_bytes=int(s.disk_gib * 2**30),
        memory_buffer_bytes=host,
        cpu_preparation_cost_per_hour=s.cpu_hour,
        concurrent_cpu_cost_per_hour=0,
        gpu_allocation_cost_per_hour=s.gpu_hour,
        storage_cost_per_gib_hour=s.storage_gib_hour,
    )
    result = []
    for c in calibration():
        n = c["workers"]
        worker_bytes = n * stats["peak_rss_bytes"]
        has_rate = stats["warm_rate"] is not None
        ideal = stats["warm_rate"] * n if has_rate else None
        concurrent = (
            stats["warm_rate"] * c["speedup_proxy"] * s.concurrent_fraction if has_rate else None
        )
        output = dict(
            rows=rows,
            features=f,
            limits=stats["limits"],
            workers=n,
            status=stats["status"],
            ideal_s=ideal,
            concurrent_s=concurrent,
            read_s=read,
            buffered_s=min(write, concurrent) if has_rate else None,
            table_bytes=table,
            worker_bytes=worker_bytes,
            reader_bytes=table * min(s.datasets, s.batch * s.prefetch),
        )
        options = {}
        if has_rate:
            rates = ProductionSupplyRates(
                workload_identity=f"{rows}x{f}/{stats['limits']}/{n}",
                standalone_datasets_per_second=min(write, ideal),
                concurrent_datasets_per_second=concurrent,
                buffered_datasets_per_second=output["buffered_s"],
                learner_datasets_per_second=s.demand,
                read_datasets_per_second=read,
                dataset_bytes_upper=table,
            )
            options = {p.mode: p for p in plan_production_supply(rates, demand).candidates}
        for mode in ("live", "buffered", "upfront"):
            p = options.get(mode)
            reasons = ["unavailable requested family"] if stats["status"] == "HOLD" else []
            ram = None
            if p:
                reasons.extend(p.reasons)
                reader = p.buffer_bytes + s.batch * table
                ram = max(worker_bytes, reader) if mode == "upfront" else worker_bytes + reader
                if ram > host:
                    reasons.append("worker and reader RAM exceeds host allowance")
            output.update(
                {
                    f"{mode}_{key}": value
                    for key, value in dict(
                        ok=p is not None and not reasons,
                        reasons=" | ".join(reasons),
                        host_bytes=ram,
                        prefill=p.prefill_datasets if p else None,
                        prep_s=p.preparation_seconds if p else None,
                        disk_bytes=p.storage_bytes if p else None,
                        cost=p.estimated_cost if p else None,
                    ).items()
                }
            )
        result.append(output)
    return result


def write_csv(path, rows):
    with path.open("x") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def write_report(root, pin, out, settings, families):
    stats = census(root, pin, families)
    out.mkdir(parents=True)
    write_csv(out / "historical.csv", calibration())
    write_csv(out / "observations.csv", stats)
    for n, f in SIZES:
        scenarios = [
            r
            for row in stats
            if (row["rows"], row["features"]) == (n, f)
            for r in project(row, settings)
        ]
        write_csv(out / f"{n}x{f}.csv", scenarios)
    receipt = dict(
        version="producer-sizing-367-v1",
        status="SCENARIO_ONLY",
        gpu_measurement="NOT_MEASURED",
        census_sha256=pin,
        families=families or "all-48",
        assumptions=asdict(settings),
        files={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(out.iterdir())},
    )
    (out / "scenario.json").write_text(
        json.dumps(receipt, sort_keys=True, allow_nan=False, indent=2) + "\n"
    )


ARM_BUDGETS = {
    "native": (14, 1200),
    "equal-weight": (20, 1152),
    "history": (10, 2400),
    "nine-wide": (10, 1200),
    "revised-split": (10, 1200),
}


def makespan(durations, assembly, workers):
    finish = [0.0] * workers
    for seconds in durations:
        heapq.heapreplace(finish, finish[0] + seconds)
    return max(finish) + assembly


def cpu_requirement(durations, assembly, rate):
    """Minimum single-thread producers for another 10k-table pool at this demand."""
    if (
        not durations
        or any(not math.isfinite(t) or t <= 0 for t in durations)
        or not math.isfinite(assembly)
        or assembly < 0
        or not math.isfinite(rate)
        or rate <= 0
    ):
        raise ValueError("invalid duration or rate")
    deadline = 10000 / rate
    available = deadline - assembly

    def minimum(fraction):
        return next(
            (
                n
                for n in range(1, len(durations) + 1)
                if makespan(durations, assembly, n) <= deadline * fraction
            ),
            None,
        )

    return dict(
        ideal_lower_bound=math.ceil(math.fsum(durations) / available) if available > 0 else None,
        minimum_workers=minimum(1),
        minimum_workers_20pct_spare=minimum(0.8),
        max_parallel_blocks=len(durations),
        deadline_seconds=deadline,
    )


def arm_supply(path, pin, rate):
    """Estimate repeated-pool supply using actual inventory costs and a scenario demand."""

    if not math.isfinite(rate) or rate <= 0:
        raise ValueError("invalid consumer rate")
    data = json.loads(checked(path, pin))
    arm, blocks = data["arm"], data["blocks"]
    count, draws = ARM_BUDGETS[arm]
    ready = data["status"] == "READY"
    assembly = data["assembly_seconds"]
    if (
        data["version"] != "pilot-367-schedule-v1"
        or data["status"] not in ("READY", "HOLD")
        or not blocks
        or (ready and len(blocks) != count)
        or not math.isfinite(assembly)
        or assembly < 0
    ):
        raise ValueError("invalid inventory or schedule")
    for index, block in enumerate(blocks, blocks[0]["block"]):
        if (
            block["arm"] != arm
            or block["recipe"] != data["recipe"]
            or block["block"] != index
            or (block["rows"], block["context"]) != (4096, 3072)
            or block["proposals"] != draws
            or not math.isfinite(block["seconds"])
            or block["seconds"] <= 0
            or (
                ready
                and (
                    block["status"] != "READY"
                    or block["attempts"] != draws
                    or block["refused"] + block["accepted"] != draws
                    or not 0 <= block["selected"] <= block["accepted"]
                )
            )
        ):
            raise ValueError("invalid inventory block")
    tasks = 10000 if ready else 0
    decisions = data["decisions"]
    selected = sum(b["selected"] for b in blocks)
    surplus = decisions.get("surplus", 0)
    if (
        any(sum(b[k] for b in blocks) != data[k] for k in ("attempts", "refused"))
        or math.fsum(b["seconds"] for b in blocks) != data["prep_seconds"]
        or data["tasks"] != tasks
        or data["examples"] != tasks * 1024
        or decisions.get("scheduled", 0) != tasks
        or surplus < 0
        or (
            ready
            and (selected != tasks + surplus or decisions.get("refused", 0) != data["refused"])
        )
    ):
        raise ValueError("inconsistent schedule accounting")
    durations = [b["seconds"] for b in blocks]
    scenarios = []
    if ready:
        for workers in WORKERS:
            # One whole inventory per job. Assume unchanged timings under concurrency.
            seconds = makespan(durations, assembly, workers)
            supply = tasks / seconds
            # First batch starts at t=0. Last batch starts after 9,996 tables.
            deficit = tasks - math.floor((tasks - 4) * supply / rate)
            scenarios.append(
                dict(
                    workers=workers,
                    seconds=seconds,
                    tables_s=supply,
                    keeps_up_on_average=supply >= rate,
                    fluid_buffer_tables=max(4, deficit),
                )
            )
    return dict(
        arm=arm,
        seed=data["seed"],
        schedule_receipt_sha256=pin,
        status=data["status"],
        attempts=data["attempts"],
        refused=data["refused"],
        selected=selected,
        surplus=surplus,
        prep_worker_seconds=data["prep_seconds"],
        assembly_seconds=assembly,
        pilot_upfront_tables=10000,
        demand_tables_s=rate,
        cpu_requirement=cpu_requirement(durations, assembly, rate) if ready else None,
        gpu_measurement="NOT_MEASURED",
        scenarios=scenarios,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--published", type=Path, help="One arm assembly published.json")
    parser.add_argument("--tables-s", type=float, help="Consumer demand for this arm")
    source.add_argument("--census", type=Path, help="Directory with six CSVs and SHA256SUMS")
    parser.add_argument("--sha256", required=True, help="SHA-256 of SHA256SUMS or published.json")
    parser.add_argument(
        "--family",
        action="append",
        default=[],
        help="Explicit requested family, repeat for an equal mix. Default all 48",
    )
    parser.add_argument("--settings", type=Path, help="JSON overrides of Settings defaults")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.published:
        if args.tables_s is None or args.settings or args.family:
            parser.error("--published requires --tables-s and no census options")
        report = arm_supply(args.published, args.sha256, args.tables_s)
        with args.out.open("x") as handle:
            print(json.dumps(report, indent=2, allow_nan=False), file=handle)
        return
    if args.tables_s is not None:
        parser.error("--tables-s requires --published")
    settings = Settings(**json.loads(args.settings.read_bytes())) if args.settings else Settings()
    write_report(args.census, args.sha256, args.out, settings, args.family)


if __name__ == "__main__":
    main()
