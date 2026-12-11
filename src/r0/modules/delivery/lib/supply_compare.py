"""Conservative descriptive throughput bounds, never a GPU occupancy claim."""

from statistics import median
from typing import Any


def compare_supply_attempts(
    attempts: list[dict[str, Any]], *, device: str, min_datasets: int = 256
) -> dict[str, Any]:
    if type(min_datasets) is not int or min_datasets < 1:
        raise ValueError("minimum dataset count must be positive")
    groups: dict[str, list[dict[str, Any]]] = {}
    for attempt in attempts:
        groups.setdefault(attempt["condition"], []).append(attempt)

    def eligible(group: list[dict[str, Any]]) -> bool:
        return (
            len(group) == 3
            and {a["repeat"] for a in group} == {0, 1, 2}
            and all(
                a["status"] == "COMPLETED"
                and a.get("report", {}).get("status") == "COMPLETED"
                and not a["report"].get("instrumented", False)
                and a["report"]["accounting_reconciled"]
                and a["report"]["measured_seconds"] >= 60
                and a["report"]["warmup_seconds"] >= 10
                and a["report"]["measured_updates"] >= 8
                and a["report"]["measured_datasets"] >= min_datasets
                and a["report"]["targets_per_second"] > 0
                for a in group
            )
        )

    baseline = groups.get("resident", [])
    reference = [
        a["report"]["targets_per_second"]
        for a in baseline
        if a.get("report", {}).get("targets_per_second") is not None
    ]
    result: dict[str, Any] = {}
    for condition, group in groups.items():
        reports = [a["report"] for a in group if a.get("report")]
        rates = [r["targets_per_second"] for r in reports if r["targets_per_second"] is not None]
        low = min(rates) / max(reference) if rates and reference and max(reference) > 0 else None
        high = max(rates) / min(reference) if rates and reference and min(reference) > 0 else None
        verdict = "INSUFFICIENT_EVIDENCE"
        if device == "cpu":
            verdict = "CPU_ONLY"
        elif eligible(group) and eligible(baseline):
            if condition == "resident":
                verdict = "REFERENCE"
            elif all(r["fresh_tasks"] for r in reports):
                if all(
                    r["prefetch"] > 1 and r["generation_training_overlap_seconds"] > 0
                    for r in reports
                ):
                    if (
                        low is not None
                        and low >= 0.95
                        and max(r["data_wait_fraction"] for r in reports) <= 0.05
                        and min(r["production_to_consumption_ratio"] for r in reports) >= 0.95
                    ):
                        verdict = "KEEPS_UP"
                    elif (
                        high is not None
                        and high < 0.95
                        and min(r["data_wait_fraction"] for r in reports) > 0.05
                    ):
                        verdict = "SUPPLY_LIMITED"
                    else:
                        verdict = "INCONCLUSIVE"
                else:
                    verdict = "NO_OVERLAP_CONTROL"
        result[condition] = {
            "verdict": verdict,
            "n": len(group),
            "median_targets_per_second": median(rates) if rates else None,
            "throughput_ratio_lower": low,
            "throughput_ratio_upper": high,
            "max_data_wait_fraction": max(
                (r["data_wait_fraction"] for r in reports if r["data_wait_fraction"] is not None),
                default=None,
            ),
        }
    return result
