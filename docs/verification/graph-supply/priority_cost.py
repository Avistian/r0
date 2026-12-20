"""What if wide, minority-constrained Stage B jobs begin earlier within the same open slots?"""

import math
import sys
from dataclasses import replace
from pathlib import Path

from check_refills import need, read
from graph_supply_audit import later_wait, queue_model, window_wait
from recovered_prices import observations
from refill import write


def run(inputs, layout, audit, service, long25, folder, out):
    m, histories, origins, *_ = observations("B", "long25", long25, inputs, layout, audit, service)
    need(origins == read(folder, "balanced-b-long-inputs"), "unexpected attempts")
    rows = []
    for target in (m["mfu_pct"], 30, 50):
        tasks = {
            label: queue_model.Work([replace(t, gpu=window_wait.useful(t, target)) for t in h])
            for label, h in histories.items()
        }
        for cores in (40, 48, 56, 60, 64) if target < 30 else (64,):
            for extra in (1, 1.2):
                for threshold in (0, 96):
                    policy = queue_model.Policy("long", 128, rare=threshold)
                    clocks = {}
                    for label, job in tasks.items():
                        factor = extra * later_wait.minimum_factor(m, job.service, job.count)
                        result = job.estimate(
                            policy, factor=factor, workers=cores - 4, prefill=True
                        )
                        need(
                            math.isclose(job.service * factor, result["service_s"], rel_tol=1e-10),
                            "lost attempt",
                        )
                        loss = later_wait.bound(
                            result["modeled_wait_pct"], result["ideal_sustained_wait_floor_pct"]
                        )
                        clocks[label] = (loss, result["max_wait_s"], result["startup_seconds"])
                    worst = max(clocks, key=lambda k: clocks[k][0])
                    wait, longest, _ = clocks[worst]
                    if not threshold and target < 30:
                        (r,) = [
                            r
                            for r in read(folder, "b-packed-128-scaling")
                            if float(r["service"]) == extra
                            and int(r["cores"]) == cores
                            and int(r["learner_extra_pct"]) == 0
                        ]
                        need(
                            math.isclose(wait, float(r["wait_pct"]), abs_tol=1e-6), "wrong control"
                        )
                    rows.append(
                        dict(
                            target=target,
                            cores=cores,
                            producer=extra,
                            priority_width=threshold,
                            wait_pct=wait,
                            worst=worst,
                            longest_s=longest,
                            startup_s=max(r[2] for r in clocks.values()),
                            **{k: v[0] for k, v in clocks.items()},
                        )
                    )
    out.mkdir()
    write(out / "priority-cost.csv", rows)
    print("verified", len(rows), "controls or scenarios")


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
