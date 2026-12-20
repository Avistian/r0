"""Join verified charges at 3, 6 and 12 early windows to each pair of long stages.

Every price includes the original 10% reserve, with a second curve for the
cheaper long-stage hosts. Cost and queue flags do not include an MFU pass.
"""

import csv
import sys
from fractions import Fraction as Q
from pathlib import Path

import check_prices
import check_refills

need = check_refills.need
read = check_refills.read


def combine(early, later):
    references = {}
    for b in later:
        key = b["scenario"], int(b["cores"]), int(Q(b["slowdown_pct"]))
        need(key not in references, "duplicate base measurement")
        references[key] = b
    need(len(references) == 90, "missing later prices")
    for a in early:
        host = int(a["cores"])
        delay = int(Q(a["slowdown_pct"]))
        key = a["scenario"], min(56, host), delay
        b = references[key]
        late = Q(b["b_usd"]) + Q(b["c_usd"])
        saving = Q(b["total_usd"]) - Q(b["reduced_usd"])
        need(0 < saving < late, "unexpected host reduction")
        early_cost = Q(a["a_usd"])
        both = early_cost + late
        cheaper = both - saving
        wait = max(Q(a["wait_pct"]), Q(b["b_wait_pct"]), Q(b["c_wait_pct"]))
        alert = max(Q(a["warm_wait_pct"]), Q(b["b_wait_pct"]), Q(b["c_wait_pct"]))
        need(0 <= wait < 100 and 0 <= alert < 100, "invalid wait")
        possible = wait < 5 and cheaper <= 1250
        yield dict(
            scenario=a["scenario"],
            cores=host,
            depth=a["depth"],
            slowdown_pct=delay,
            a_usd=early_cost,
            b_usd=Q(b["b_usd"]),
            c_usd=Q(b["c_usd"]),
            total_usd=both,
            reduced_usd=cheaper,
            reduced_margin=1250 - cheaper,
            a_wait_pct=Q(a["wait_pct"]),
            b_wait_pct=Q(b["b_wait_pct"]),
            c_wait_pct=Q(b["c_wait_pct"]),
            warm_a_wait_pct=Q(a["warm_wait_pct"]),
            linear=host > 56,
            within_cost_wait=wait < 5 and both <= 1250,
            reduced_within_cost_wait=possible,
            reduced_within_cost_warm=alert < 5 and cheaper <= 1250,
        )


def write(rows, dest):
    need(len(rows) == 90, "incomplete inventory")
    with dest.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, rows[0], lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {k: format(float(v), ".9g") if isinstance(v, Q) else v for k, v in row.items()}
            )


def run(guarded, screened, folder, out):
    check_refills.audit(screened, folder, folder)
    early = read(folder, "refill-prices")
    out.mkdir()
    for balanced in (False, True):
        check_prices.prices(guarded, folder, balanced=balanced)
        prefix = "balanced-" if balanced else ""
        for depth in ("", "deeper-"):
            stem = prefix + depth
            later = read(folder, stem + "schedule-cost")
            rows = list(combine(early, later))
            write(rows, out / (stem + "refill-combined.csv"))


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
