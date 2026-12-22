"""Scenario prices from prior runs. No new measurements or spending authority."""

import csv
import hashlib
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from graph_supply import demand

EVIDENCE = Path(__file__).resolve().parents[2] / "docs" / "verification"
PERIODS = "150996ec2b6785001cfedc639298b32aa39e7f15d2d82b85ad50077f34de8527"
BOUNDARY = "f5e6f0ae3f7f528037996e0e911431c48487a668b59f4f67ae1ca548d75036f9"


def stressed_seconds(active, overhead):
    """Reduce throughput by 15% for both the price scenario and the reservation limit."""
    return active / 0.85 + overhead


@dataclass(frozen=True)
class Calibration:
    mfu: float
    usd_per_s: float
    supply_s: float
    overhead_s: float
    boundary_s: float

    def price(self, row):
        # The 60k x 512 measurements already include supply and transfers.
        exact = row["exact"] * self.boundary_s
        model = (row["flops"] - row["exact_flops"]) / demand.PEAK
        supply = (row["tables"] - row["exact"]) * self.supply_s
        setup = row["tables"] * self.overhead_s
        active = max(supply, model / self.mfu) + exact
        return dict(
            active_s=active,
            overhead_s=setup,
            supply_s=supply,
            base_usd=(active + setup) * self.usd_per_s,
            stress_usd=stressed_seconds(active, setup) * self.usd_per_s,
            at30_usd=(max(supply, model / 0.30) + exact + setup) * self.usd_per_s,
            boundary_usd=exact * self.usd_per_s,
        )


def _read(name, digest):
    data = (EVIDENCE / name).read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError("changed historical price calibration")
    return list(csv.DictReader(data.decode().splitlines()))


@lru_cache(maxsize=1)
def calibrations():
    tail = _read("graph-supply/gate-live.csv", BOUNDARY)[-1]
    measured = float(tail["seconds"]) / int(tail["tables"])
    rows = _read("rehearsal/rising/periods.csv", PERIODS)
    result = {}
    for stage in "ABC":
        data = [r for r in rows if r["arm"] == "rising" and r["stage"] == stage]
        n = sum(int(r["tables"]) for r in data)
        first = data[0]
        result[stage] = Calibration(
            float(first["mfu"]),
            float(first["rate"]) * float(first["ratio"]),
            sum(float(r["supply_s"]) for r in data) / n,
            sum(float(r["overhead_s"]) for r in data) / n,
            measured,
        )
    return result


def summarize(rows):
    costs = Counter()
    stages = []
    for stage, calibration in calibrations().items():
        selected = [r for r in rows if r["stage"] == stage]
        totals = Counter()
        for row in selected:
            totals.update(calibration.price(row))
        costs.update(totals)
        counts = {
            key: sum(r[key] for r in selected)
            for key in (
                "tables",
                "equal",
                "classification",
                "regression",
                "cheap",
                "wide",
                "over_4096",
                "over_25000",
                "over_50000",
                "long_wide",
                "exact",
                "batches",
                "flops",
            )
        }
        size = counts["tables"]
        stages.append(
            dict(
                stage=stage,
                windows=len(selected),
                **counts,
                mean_rows=sum(r["rows"] for r in selected) / size,
                mean_features=sum(r["features"] for r in selected) / size,
                max_batch=max(r["max_batch"] for r in selected),
                predicted_peak_gib=max(r["predicted_peak_gib"] for r in selected),
                **totals,
            )
        )
    return dict(stages=stages, **costs)
