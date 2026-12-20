"""Exercise the first eight planned typed binary positions in each stage."""

import json
import sys
from pathlib import Path

from graph_supply import campaign, graph, plan, variable
from graph_supply_audit import later

source, layout, audit = map(Path, sys.argv[1:])
graph.install(source)
for stage in ("B", "C"):
    series, _ = later.selected(layout, audit, stage, "initial", 3, balanced=True)
    case = series.cases[0]
    groups = {s: g for g in series.groups[: series.ends[0]] for s in g.slots}
    slots = [s for s in range(case.count) if case.role(s)[2]][:8]
    grants = []
    ledger = campaign.Ledger(case.offset, case.count, grants.append)
    for slot in slots:
        tag = case.role(slot)[2]
        group = groups[slot]
        n = min(4096, 3 * group.rows // 4)
        counts = []
        for i in range(2048):
            job = variable.issue(
                slot,
                group.rows,
                case.count,
                case.offset,
                i,
                None,
                role=case.role,
                overflow=ledger.grant,
            )
            item, r = plan.produce(job, width=group.width)
            if item is not None:
                assert r["oob"] == "accepted"
                assert r["selected"] == tag
                assert r["fit_rows"] == n
                k = r["min_class"]
                assert k * 3072 >= 32 * n
                assert (k * 3072 <= 612 * n) == (tag == "rare")
                print(
                    json.dumps(
                        dict(
                            stage=stage,
                            slot=slot,
                            tag=tag,
                            rows=group.rows,
                            width=group.width,
                            fit=n,
                            k=k,
                            address=r["address"],
                            attempts=i + 1,
                            refused=counts,
                        )
                    ),
                    flush=True,
                )
                break
            assert r["reason"]
            counts.append(r["reason"])
        else:
            raise ValueError("unfilled slot")
    print(stage, "grants", len(grants), flush=True)
