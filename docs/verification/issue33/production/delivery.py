"""Write the local CPU benchmark input or tabulate the resulting event streams."""

import copy
import json
import sys
from collections import Counter
from pathlib import Path

from supply import write_csv


def configure(out):
    base = Path(__file__).resolve().parents[2] / "issue33-target/cpu-target-config.json"
    d = json.loads(base.read_bytes())
    prototype = d["manifest"]["tasks"][0]
    tasks = []
    for i in range(12):
        t = copy.deepcopy(prototype)
        t["request"].update(start=i, max_bytes=4000000)
        t["request"]["recipe"].update(
            rows=64, context_rows=48, features=4, signal_features=2, active_features=2
        )
        tasks.append(t)
    d["manifest"]["tasks"] = tasks
    d["batch_datasets"] = 4
    d["training"]["model"].update(max_queries=16, max_context=48)
    with out.open("x") as f:
        f.write(json.dumps(d, indent=2) + "\n")


def tabulate(packet):
    rows = []
    for a in json.loads((packet / "attempts.json").read_text()):
        if a["phase"] != "comparison":
            continue
        assert a["status"] == "COMPLETED"
        events = list(
            map(json.loads, (packet / a["path"] / "events.jsonl").read_text().splitlines())
        )
        counts = Counter(e["event"] for e in events)
        t = {e["pass_number"]: e["seconds"] for e in events if e["event"] == "pass_complete"}
        assert counts["consumed"] == 48
        assert counts["update"] == 12
        assert a["report"]["accounting_reconciled"]
        assert a["report"]["identity_integrity"]
        rows.append(
            dict(
                mode=a["condition"],
                repeat=a["repeat"] + 1,
                first_s=t[1],
                two_s=t[2],
                four_s=t[4],
                warm_s=(t[4] - t[1]) / 3,
                allocation_s=a["seconds"],
                wait_s=a["report"]["data_wait_seconds"],
                peak_bytes=a["report"]["peak_storage_bytes"],
                generated=counts["accepted"],
                reads=counts["read"],
                evictions=counts["evicted"],
            )
        )
    assert len(rows) == 21
    write_csv("delivery", rows)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    {"configure": configure, "summarize": tabulate}[sys.argv[1]](Path(sys.argv[2]))
