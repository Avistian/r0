import collections
import hashlib
import json
import math
import pathlib

p = pathlib.Path("/tmp/r0-process-final")
q = pathlib.Path("/tmp/r0-process-final-copy")
r = json.loads((p / "report.json").read_text())
env = json.loads((p / "environment.json").read_text())
assert not env["dirty"]
assert not (p / "source.patch").read_bytes()
comparisons = [a for a in r["attempts"] if a["phase"] == "comparison"]
assert len(r["attempts"]) == 27
assert len(comparisons) == 24
identities = {}
total = 0
process_pids = set()
strata = set()
largest_inflight = 0
for a in comparisons:
    assert a["status"] == "COMPLETED"
    assert a["returncode"] == 0
    assert a["reason"] is None
    ev = [json.loads(s) for s in (p / a["path"] / "supply-events.jsonl").read_text().splitlines()]
    cfg = next(e for e in ev if e["event"] == "supply_started")
    assert not cfg["instrumented"]
    rep = a["report"]
    gen = {e["index"]: e for e in ev if e["event"] == "generated"}
    given = [e for e in ev if e["event"] == "delivered"]
    updates = [e for e in ev if e["event"] == "supply_update"]
    measured = [e for e in updates if e["phase"] == "measure"]
    start = next(e["started"] for e in ev if e["event"] == "measurement_started")
    end = next(e["finished"] for e in ev if e["event"] == "measurement_finished")
    targets = sum(e["targets"] for e in measured)
    total += targets
    assert math.isclose(targets / (end - start), rep["targets_per_second"])
    assert targets == rep["measured_targets"]
    assert math.isclose(sum(e["wait"] for e in measured) / (end - start), rep["data_wait_fraction"])
    assert math.isclose(sum(rep["pipeline_profile"].values()), end - start)
    assert (
        sum(g["targets"] for g in gen.values() if start <= g["received"] <= end)
        == rep["produced_targets_during_measurement"]
    )
    for g in given:
        idx = g["index"] if cfg["mode"] == "stream" else g["index"] % cfg["resident_pool_size"]
        item = gen[idx]
        pair = (item["key"], item["content"])
        assert item["key"] == g["key"]
        assert identities.setdefault(idx, pair) == pair
    assert [e["index"] for e in ev if e["event"] == "acknowledged"] == list(range(len(given)))
    if cfg["mode"] == "stream":
        outstanding = set()
        for e in ev:
            if e["event"] == "queued":
                outstanding.add(e["index"])
                largest_inflight = max(largest_inflight, len(outstanding))
                assert len(outstanding) <= cfg["prefetch"] * cfg["batch_size"]
            elif e["event"] == "acknowledged":
                outstanding.remove(e["index"])
        cohort = [
            gen[g["index"]]
            for u in measured
            for g in given[(u["step"] - 1) * cfg["batch_size"] : u["step"] * cfg["batch_size"]]
        ]
        grouped = collections.defaultdict(list)
        for item in cohort:
            grouped[item["stratum"]].append(item)
        strata.update(grouped)
        for name, items in grouped.items():
            row = rep["generator_profile"]["strata"][name]
            assert row["datasets"] == len(items)
            for key in (
                "generation_seconds",
                "validation_seconds",
                "hash_seconds",
                "serialization_seconds",
                "cpu_seconds",
            ):
                assert math.isclose(sum(i[key] for i in items), row[key])
    if cfg["backend"] == "processes":
        pids = {g["pid"] for g in gen.values()}
        process_pids.update(pids)
        assert cfg["trainer_pid"] not in pids
        assert len(pids) == cfg["workers"]
        assert all(g["numerical_threads"] == 1 for g in gen.values())
counts = collections.Counter(a["condition"] for a in comparisons)
assert set(counts.values()) == {3}
assert all(v["verdict"] == "CPU_ONLY" for v in r["conditions"].values())
diag = next(a for a in r["attempts"] if a["phase"] == "diagnostic")
assert diag["report"]["instrumented"]
assert all(not a["report"]["instrumented"] for a in r["attempts"] if a["phase"] == "batch-pilot")
assert (p / diag["path"] / "operator-trace.json").stat().st_size > 0
files = [f for f in p.rglob("*") if f.is_file()]
missing = []
mismatch = []
for f in files:
    dst = q / f.relative_to(p)
    if not dst.is_file():
        missing.append(str(f.relative_to(p)))
    elif hashlib.sha256(f.read_bytes()).digest() != hashlib.sha256(dst.read_bytes()).digest():
        mismatch.append(str(f.relative_to(p)))
print(
    dict(
        attempts=len(r["attempts"]),
        comparisons=len(comparisons),
        condition_counts=dict(counts),
        targets=total,
        identity_indices=len(identities),
        strata=sorted(strata),
        distinct_process_pids=len(process_pids),
        largest_outstanding=largest_inflight,
        copied_files_checked=len(files),
        copy_missing=missing,
        copy_mismatches=mismatch,
        diagnostic_trace_bytes=(p / diag["path"] / "operator-trace.json").stat().st_size,
    )
)
