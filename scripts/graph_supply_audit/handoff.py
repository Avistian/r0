"""A data-free, CPU-only handoff check with full-size generated examples."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from graph_supply import graph, plan
from graph_supply.measure import isolate
from graph_supply.transport import Slots

from r0.modules.episodes import CompactPredictorView, Feature
from r0.modules.model import TabICLv2, TabICLv2Config


def check(job):
    if job.group not in ("native", "typed") or job.rows != 4096 or job.classes not in (0, 2):
        raise ValueError("expected an unmodified 4k binary or regression slot")
    prepared, stats = plan.produce(job)
    if prepared is None:
        raise graph.Refused(stats["reason"])
    # Construct an independent view from the same raw request. No early screening.
    levels = plan.levels(job)
    request = graph.Request(
        job.address, job.rows, levels, job.classes, independent=job.group == "typed"
    )
    original = graph.draw(request)
    x, y = original.x, original.y
    c = request.context
    codes = np.where(np.asarray(levels) > 0, 3, 1).astype(np.uint8)
    view = CompactPredictorView(
        "binary" if job.classes else "regression",
        tuple(Feature(str(j), "categorical" if k else "continuous") for j, k in enumerate(levels)),
        x,
        np.broadcast_to(codes, x.shape).copy(),
        tuple(map(str, range(max(levels)))),
        tuple(map(str, range(len(x)))),
        c,
        tuple(map(str, y[:c])) if job.classes else tuple(y[:c].tolist()),
        tuple(map(str, range(job.classes))),
        "declared" if job.classes else None,
    )
    model = TabICLv2(
        TabICLv2Config(profile="cpu", v2_layout=True), rng=torch.Generator().manual_seed(415)
    )
    slots = Slots(1, job.rows, 512)
    slots.write(0, 0, prepared, job.classes)
    batch = slots.view(0, [stats])
    batch.check(1, job.rows, 512)
    np.testing.assert_array_equal(batch.labels[0], y[c:])
    with torch.inference_mode():
        baseline = model.forward_tables([view])[0]
        logits = model.forward_prepared_tables(
            torch.from_numpy(batch.values), torch.from_numpy(batch.support)
        )[0]
        torch.testing.assert_close(logits, baseline.raw, atol=0, rtol=0)
        if not job.classes and (
            baseline.target_location != prepared.location or baseline.target_scale != prepared.scale
        ):
            raise ValueError("regression scaling changed")
    slots.close()
    return dict(
        shape=list(x.shape),
        query_outputs=list(logits.shape),
        exact=True,
        categories=stats["categories"],
        address=job.address,
        classes=job.classes,
    )


def main(root):
    torch.set_num_threads(1)
    graph.install(root)
    schedule = plan.Plan(4096, offset=100000)
    jobs = [j for j in (schedule.issue(s) for s in range(33)) if j.slot in (5, 32)]
    ok = True
    for job, r in isolate(check, jobs, workers=1, memory=2990, timeout=420):
        print(json.dumps(dict(slot=job.slot, **r), allow_nan=False), flush=True)
        ok = ok and r.get("exact", False)
    return 0 if ok else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, required=True)
    raise SystemExit(main(parser.parse_args().upstream))
