"""Audit matched activation-storage trials independently of their training clocks."""

import math

from graph_supply import a100


def pairs(groups):
    cases = a100.storage_cases()
    timings = groups["resident"]
    probes = groups["precision"]
    if len(cases) != len(timings) or len(probes) * 2 != len(cases):
        raise ValueError("incomplete precision experiment")
    result = []
    for i, probe in enumerate(probes):
        old, new = cases[2 * i : 2 * i + 2]
        before, after = timings[2 * i : 2 * i + 2]
        if (
            before["name"] != old.name
            or before["bf16_grid"] is not False
            or after["name"] != new.name
            or after["bf16_grid"] is not True
            or probe["name"] != new.name
            or probe["grid_dtype"] != "torch.bfloat16"
            or not before["parameters"] == after["parameters"] == probe["elements"] > 0
            or any(
                not math.isfinite(probe[k]) or probe[k] < 0
                for k in ("initial_loss", "bf16_loss", "relative_predictions", "relative_gradients")
            )
        ):
            raise ValueError("inconsistent precision comparison")
        result.append(
            dict(
                rows=new.rows,
                head="classification" if new.classification else "regression",
                speedup=before["seconds"] / after["seconds"],
                saved_gib=before["peak_gib"] - after["peak_gib"],
                **probe,
            )
        )
    return result
