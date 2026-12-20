"""What can the mean generator rate alone rule out?

Run with a receipt directory and a fresh output CSV. No training or network.
This intentionally ignores the delays from cold starts and queue imbalances.
"""

import argparse
import csv
import math
from pathlib import Path

TARGET_TABLES = 49057200
PEAK_GFLOPS = 312000
RETENTION = 0.99


def check(ok, detail):
    if not ok:
        raise ValueError(detail)


def row(name, work, service, cores, factor, later):
    """Price a given mean service cost. The 1% jitter allowance enters once."""
    check(
        type(cores) is int
        and 4 <= cores <= 64
        and 0 < service < math.inf
        and 0 < work < math.inf
        and 0 < later < 900
        and factor in (1, 1.2),
        "invalid resource or workload",
    )
    rate = 0.000747 + cores * 0.0000131 + 48 * 0.00000222
    cap = (cores - 3) / (service * factor)
    net = cap * RETENTION
    best = 100 * net * work / PEAK_GFLOPS
    data = dict(
        law=name,
        cores=cores,
        stress=factor,
        gflops=work,
        service_s=service * factor,
        capacity_tables_s=cap,
        best_timed_mfu_pct=best,
        min_usd_at_capacity=later + rate * TARGET_TABLES / (0.9 * net),
    )
    for target in (30, 50):
        need = PEAK_GFLOPS * target / (100 * work)
        ratio = net / need
        data[f"need_{target}_tables_s"] = need
        data[f"needed_speedup_{target}"] = max(1.0, 1.0 / ratio)
        data[f"active_{target}_wait_possible"] = ratio > 0.95 and not math.isclose(
            ratio, 0.95, rel_tol=1e-12
        )
        data[f"overall_{target}_possible"] = ratio >= 1
    for limit in (900, 1250):
        minimum = rate * TARGET_TABLES / (0.9 * (limit - later))
        data[f"min_{limit}_tables_s"] = minimum
        data[f"min_{limit}_mfu_pct"] = 100 * minimum * work / PEAK_GFLOPS
    return data


def read(root, name):
    with (root / f"{name}.csv").open() as source:
        return list(csv.DictReader(source))


def bounds(root):
    # The cost of the last two stages is fixed here to isolate the effect of N.
    # Preserve the measured full-worker clocks, 24 CPU cores and 48 GiB per stage.
    costs = read(root, "height-cost")
    tail = {float(c["later_worker_usd"]) for c in costs}
    check(len(tail) == 1, "inconsistent B/C allowance")
    later = tail.pop()
    planned = read(root, "schedule-masked")
    a, b, c = planned
    check(
        [(r["stage"], int(r["tables"])) for r in (a, b, c)]
        == [("A", TARGET_TABLES), ("B", 822400), ("C", 120400)],
        "different training counts",
    )
    actual = float(a["flops"]) / TARGET_TABLES / 1e9
    check(a["recipe"] == "C128M6", "wrong plan")
    (linked,) = read(root, "linked-summary")
    (source,) = read(root, "queue-inputs")
    check(
        source["measured"] == "False"
        and source["plan"] == "181b19ee8b37511531c4d5ffb5aae333104152efa980fc37637f82662081a05a",
        "different queue plan",
    )
    check(
        sum(int(source[k]) for k in ("trace_graphs", "trace_reused", "trace_equal")) == 120000,
        "wrong supply count",
    )
    observed = float(linked["proposal_wall_s"]) / int(linked["tables"])
    service = max(float(source["service"]) / 120000, observed * float(source["floor"]))
    all_rates = read(root, "queue-rates")
    for stress, label in ((1, "budget"), (1.2, "cpu20")):
        subset = [r for r in all_rates if r["scenario"] == label and r["rate"] == "charged"]
        check(
            {int(r["cores"]) for r in subset} == {44, 48, 50, 52, 54, 56}
            and len(subset) == 6
            and all(
                math.isclose(float(r["service_s"]) / 120000, service * stress, rel_tol=1e-7)
                for r in subset
            ),
            "unmatched queue service",
        )
        for cores in (48, 52, 54, 56, 60, 64):
            yield row("C128M6", actual, service, cores, stress, later)
    for label, minimum in (("middle", 512), ("high", 1024)):
        yield from alternate(root, costs, later, label, minimum)


def alternate(root, costs, later, label, minimum):
    tall = read(root, f"{label}-plan")
    law = f"log-{minimum}-4096"
    check(all(r["law"] == law + "-m6-screen-1" for r in tall), "wrong height law")
    check(len(tall) == 3 and all(int(r["tables"]) == 10000 for r in tall), "wrong alternate supply")
    # Price the specified height law, keeping its finite realization separate.
    reference = {float(r["gflops"]) for r in costs if r["height_law"] == law}
    check(len(reference) == 1, "unmatched alternate height")
    work = reference.pop()
    trials = read(root, f"{label}-service")
    expected = sum(int(r["flops"]) for r in tall) / 1e9 / 30000
    for stress in (1, 1.2):
        subset = [r for r in trials if float(r["stress"]) == stress]
        check(
            len(subset) == 10
            and {(int(r["cores"]), int(r["target_pct"])) for r in subset}
            == {(n, t) for n in (48, 52, 56, 60, 64) for t in (30, 50)},
            "wrong high queue grid",
        )
        independent = {float(r["service_s"]) / 30000 / stress for r in subset}
        check(len(independent) == 1, "inconsistent alternate service")
        seconds = independent.pop()
        for r in subset:
            check(
                r["measured"] == "False"
                and r["law"] == tall[0]["law"]
                and int(r["workers"]) == int(r["cores"]) - 3
                and math.isclose(
                    3120 * float(r["target_pct"]) / float(r["demand"]), expected, rel_tol=1e-8
                ),
                "unmatched alternate work",
            )
            check(
                math.isclose(
                    float(r["ceiling"]), int(r["workers"]) / (seconds * stress), rel_tol=1e-7
                ),
                "wrong service denominator",
            )
        for cores in (48, 52, 54, 56, 60, 64):
            yield row(law, work, seconds, cores, stress, later)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    report = list(bounds(args.root))
    with args.out.open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(report[0]), lineterminator="\n")
        writer.writeheader()
        for record in report:
            writer.writerow(
                {k: f"{v:.10g}" if isinstance(v, float) else v for k, v in record.items()}
            )
