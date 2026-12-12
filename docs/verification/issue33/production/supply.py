"""Offline four-dataset supply audit for the f946270a A100 batching protocol."""

import csv
import hashlib
import json
import sys
from pathlib import Path
from statistics import median


def deadlines(order, arrivals, starts):
    """Compare frozen publication times with whole-batch demand at update start."""
    if len(order) != 4 * len(starts) or sorted(order) != sorted(arrivals):
        raise ValueError("expected four unique datasets per update")
    rows = []
    late = []
    for j, at in enumerate(starts):
        batch = order[4 * j : 4 * j + 4]
        published = sum(t <= at for t in arrivals.values())
        missing = [i for i in batch if arrivals[i] > at]
        late.extend(missing)
        rows.append(
            dict(
                update=j + 1,
                start_s=at,
                published=published,
                deficit=max(0, 4 * (j + 1) - published),
                late_ids=" ".join(map(str, missing)),
                lead_s=max(0, max(arrivals[i] - at for i in batch)),
            )
        )
    return rows, late


def write_csv(name, rows):
    with open(name + ".csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def run(p):
    def load(name):
        return json.loads((p / name).read_bytes())

    cpu, gpu = load("cpu-result.json"), load("gpu-result.json")
    rates = load("../../pricing.json")
    assert (cpu["status"], gpu["status"]) == ("PREPARED", "COMPLETED")
    assert cpu["protocol_sha256"] == gpu["protocol_sha256"] == p.name
    assert cpu["source_revision"] == gpu["source_revision"]
    q = gpu["qualification"]
    assert (q["evidence_status"], q["status"]) == ("MEASURED", "ROLLING_SCALING_ONLY")
    cases = {c["name"]: c for c in q["cases"]}

    def snapshot(file):
        raw = (p / "gpu-snapshot" / file).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == gpu["snapshot"]["sha256"][file]
        return raw

    def timeline(s):
        spans = s["update_spans"]
        assert len(spans) == 24
        assert s["warmup_updates"] == 2
        assert all(u["datasets"] == 4 for u in spans)
        assert s["measurement_started"] == spans[2]["started"]
        assert s["measurement_finished"] == spans[-1]["finished"]
        return [u["started"] - s["measurement_started"] for u in spans[2:]]

    results, details = [], []
    identities = None
    for name, c in sorted(cases.items()):
        if not c["workers"]:
            continue
        s = c["supply"]
        base = cases[f"compact-r{c['repeat']}"]["supply"]
        pre = json.loads(snapshot("prepare-" + name + ".json"))["metrics"]
        assert s["rolling_events"].startswith("../")
        events = list(map(json.loads, snapshot(s["rolling_events"][3:]).splitlines()))
        k = s["rolling_current_open_event_index"]
        assert events[k]["event"] == "opened"
        prefill = [e for e in events[:k] if e["event"] == "produced"]
        live = [e for e in events[k:] if e["event"] == "produced"]
        assert sorted(e["index"] for e in prefill) == list(range(8))
        assert sorted(e["index"] for e in live) == list(range(8, 96))
        assert sorted(e["index"] for e in events if e["event"] == "reclaimed") == list(range(96))
        receipts = {e["index"]: e["receipt"] for e in prefill + live}
        content = {i: r["task_content"] for i, r in receipts.items()}
        if identities is None:
            identities = content
        assert identities == content
        size = {i: r["file"]["bytes"] for i, r in receipts.items()}
        order = s["delivery_order"]
        assert order[:8] == list(range(8))
        if c["batching"] == "ordered":
            assert order == list(range(96))
        else:
            assert order == [
                i for e in events if e["event"] == "batch_selected" for i in e["indices"]
            ]
        start = s["measurement_started"]
        arrival = {e["index"]: e["monotonic"] - start for e in live}
        first = min(e["worker_started"] for e in live) - start
        assert max(arrival.values()) <= s["seconds"] + 1e-6
        ready = sum(t <= 0 for t in arrival.values())
        prep = next(v["seconds"] for v in cpu["steps"] if v["name"] == "prepare-" + name)
        train = next(v["seconds"] for v in gpu["steps"] if v["name"] == "train-" + name)
        row = dict(
            case=name,
            workers=c["workers"],
            policy=c["batching"],
            repeat=c["repeat"],
            measured_s=s["seconds"],
            measured_rate=s["datasets_per_second"],
            wait_pct=100 * s["data_wait_fraction"],
            compact_rate=base["datasets_per_second"],
            warmup_s=start - s["update_spans"][0]["started"],
            ready_at_start=ready,
            measured_publication_rate=(88 - ready) / s["seconds"],
            active_rate=88 / (max(arrival.values()) - first),
            worker_head_start_s=-first,
            prefill_bytes=sum(size[i] for i in range(8)),
            total_bytes=sum(size.values()),
            peak_rolling_bytes=s["rolling_metrics"]["peak_disk_bytes"],
            prefill_producer_s=pre["producer_wall_seconds"],
            cpu_prepare_s=prep,
            gpu_train_s=train,
            step_usd=(
                prep * rates["cpu_allocation_cost_per_hour"]
                + train * rates["gpu_allocation_cost_per_hour"]
            )
            / 3600,
        )
        for label, clock, shift in [("actual", s, 0), ("compact", base, 0), ("cold", base, first)]:
            trace, late = deadlines(
                order[8:], {i: t - shift for i, t in arrival.items()}, timeline(clock)
            )
            details.extend(dict(case=name, clock=label, **item) for item in trace)
            row[label + "_deficit"] = max(item["deficit"] for item in trace)
            row[label + "_late"] = len(late)
            row[label + "_lead_s"] = max(item["lead_s"] for item in trace)
            row[label + "_stage_bytes"] = row["prefill_bytes"] + sum(size[i] for i in late)
        results.append(row)
    summary = []
    for w in [8, 16]:
        for policy in ["ordered", "ready-first"]:
            group = [r for r in results if (r["workers"], r["policy"]) == (w, policy)]
            assert sorted(r["repeat"] for r in group) == [1, 2, 3]
            summary.append(
                dict(
                    workers=w,
                    policy=policy,
                    **{key: median(r[key] for r in group) for key in list(group[0])[4:]},
                )
            )
    assert len(results) == 12
    write_csv("cases", results)
    for clock in ("actual", "compact", "cold"):
        write_csv("demand-" + clock, [r for r in details if r["clock"] == clock])
    write_csv("medians", summary)
    print(gpu["source_revision"], p.name)
    print(
        "Phase list USD",
        sum(
            x["total_function_seconds"] * rates[role + "_allocation_cost_per_hour"] / 3600
            for x, role in [(cpu, "cpu"), (gpu, "gpu")]
        ),
    )


if __name__ == "__main__":
    run(Path(sys.argv[1]).resolve())
