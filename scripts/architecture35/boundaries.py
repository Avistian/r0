"""Additional shape diagnostics after the comparison survey. No change to model selection."""

import hashlib
import json
import math
import time

import torch
from graph_supply.demand import context_size

from . import compute, continuation, frozen, screen, train

HEIGHTS = (25000, 60000)
MARGIN_S = 100


def grid():
    for rows in HEIGHTS:
        for arm in train.RETAINED:
            for cls in (True, False):
                yield dict(
                    arm=arm, rows=rows, classification=cls, features=512, context=context_size(rows)
                )


def measure(stop_at, emit):
    """Use only the remaining time inside the original reservation. Never open another call."""
    for batch in grid():
        if time.monotonic() + MARGIN_S >= stop_at:
            emit(stage="boundary", status="NOT_RUN", **batch)
            continue
        emit(stage="boundary_start", **batch)
        # Each shape gets fresh weights and compiler state, even after an OOM.
        torch.compiler.reset()
        screen.release()
        screen.start()
        run = None
        try:
            recipe = train.Recipe(
                batch["arm"],
                min(frozen.SCHEDULES),
                "medium",
                continuation.STEPS,
                "muon",
                extend=True,
            )
            run = train.Run(recipe, "cuda")
            run.compile()

            def record(**timing):
                timing.pop("stage")
                emit(stage="boundary", status="MEASURED", **timing)

            screen.allocation(run, batch["rows"], batch["classification"], record, repeats=1)
        except torch.cuda.OutOfMemoryError:
            emit(stage="boundary", status="OOM", **batch, **screen.memory())
        finally:
            del run
    screen.release()


def validate(rows):
    if len(rows) != len(list(grid())):
        raise ValueError("incomplete boundary diagnostics")
    expired = False
    for spec, row in zip(grid(), rows, strict=True):
        if row.get("stage") != "boundary" or any(row.get(k) != v for k, v in spec.items()):
            raise ValueError("unmatched architecture boundary")
        if row["status"] == "NOT_RUN":
            expired = True
            if row.keys() - spec.keys() - {"elapsed", "status", "stage"}:
                raise ValueError("timing for a skipped boundary")
            continue
        if expired or row["status"] not in ("MEASURED", "OOM"):
            raise ValueError("invalid boundary status")
        if not 0 < row["peak_gib"] <= row["reserved_gib"] < math.inf:
            raise ValueError("invalid boundary allocation")
        if row["status"] == "OOM":
            if (
                row.keys()
                - spec.keys()
                - {"elapsed", "status", "stage", "peak_gib", "reserved_gib"}
            ):
                raise ValueError("timing for an OOM")
            continue
        flops = compute.forward(
            "medium", row["arm"], row["rows"], 512, row["context"], row["classification"]
        )
        loss = "cross_entropy" if row["classification"] else "pinball"
        if (
            row["step"] != 2
            or not 0 <= row[loss] < math.inf
            or not 0 <= row["grad_norm"] < math.inf
            or not 0 < row["inference_s"] < math.inf
            or not 0 < row["inference_peak_gib"] < math.inf
            or row["forward_flops"] != flops
            or not math.isclose(compute.rate(flops, row["training_s"]), row["mfu"])
        ):
            raise ValueError("invalid long-context measurement")
    return hashlib.sha256(json.dumps(rows, allow_nan=False, sort_keys=True).encode()).hexdigest()
