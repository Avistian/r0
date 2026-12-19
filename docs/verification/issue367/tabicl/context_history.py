"""Cross-check a context reservation and its detached artifacts before any continuation."""

import argparse
import csv
import json
import math
import sys
from decimal import Decimal
from pathlib import Path
from statistics import mean

from context_outcomes import REVISION
from mixture367 import (
    collect_reference,
    context_probe,
    context_training,
    modal_reference,
    reference_reservation,
    reference_resume,
    tabicl_transfer,
)
from official_reference import no_network


def read(p):
    return json.loads(p.read_bytes())


def rows(p):
    return list(map(json.loads, p.read_bytes().splitlines()))


def sha(p):
    return reference_resume.digest(p)


def check_upload(sub, proposed):
    linked = sub.get("linked_readonly_archive", False)
    if type(linked) is not bool or linked is not proposed.get("linked_readonly_archive", False):
        raise ValueError("different archive handling")


def verify(args, folder, condition, expected_start, *, revision=REVISION):
    if not __debug__:
        raise RuntimeError("verification requires assertions")
    parent = args.runs / ("paper-v2-search-repeat-" + condition[-1])
    while (parent / "continuation").is_dir():
        parent = parent / "continuation"
    ledger, dry = args.ledger, args.dry
    proposed = read(dry / (condition + ".json"))
    sub, _ = collect_reference.reservation(folder, ledger)
    spec = modal_reference.spec(condition)
    if ("training_bank" in spec) == (revision == REVISION):
        raise ValueError("different revision for this training bank")
    key, _, audits, _ = context_training.binding(spec)
    assert key == condition
    assert spec == sub["spec"] == proposed["spec"]
    assert sub["revision"] == revision == proposed["revision"]
    assert sub["context_checks"] == audits
    check_upload(sub, proposed)
    assert context_probe.paired_dry_runs(dry, sub, modal_reference.spec) == sub["context_checks"]
    for field in (
        "typed_archive_sha256",
        "context_parent",
        "query_sha256",
        "support_sha256",
        "training_views",
        "schedule_sha256",
        "updates",
        "modeled_usd",
        "seed",
    ):
        assert sub[field] == proposed[field], field
    assert not sub["read_only"]
    assert Decimal(sub["modeled_usd"]) == Decimal("1.98519224")
    assert Decimal(sub["reserved_total_usd"]) <= Decimal(250)
    start = sub.get("continuation", {}).get("step", 0)
    assert start == expected_start
    dst = folder / "interrupted" if (folder / "interrupted").is_dir() else folder
    assert not dst.is_symlink()
    assert (dst / "manifest.json").is_file()
    manifest = read(dst / "manifest.json")
    full = collect_reference.validate(manifest, sub)
    assert full == (dst == folder)
    for k, d in manifest.items():
        assert sha(dst / k) == d, k
    audit = read(dst / "audit.json")
    assert audit.get("continuation") == sub.get("continuation")
    source = context_probe.check(audit)
    assert source == sub["context_parent"]
    assert source == context_probe.parent_reference(spec, read(parent / "submission.json"))
    plan, raw = modal_reference.plan_run(audit, revision, True)
    assert raw == (dst / "audit.json").read_bytes()
    assert all(sub[k] == v for k, v in plan.items())
    events = rows(dst / "metrics.jsonl")
    last = events[-1]
    stop = last["step"]
    assert 0 <= start <= stop <= 2500
    assert (
        events[0]["initial_fingerprint"]
        == spec["initial_fingerprint"]
        == read(parent / "measurement.json")["fingerprint"]
    )
    earlier = rows(parent / "metrics.jsonl")[-1]
    equal = all(events[0][key] == earlier[key] for key in ["metrics", "balanced_validation"])
    diff = abs(events[0]["balanced_validation"]["macro"] - earlier["balanced_validation"]["macro"])

    assert diff < 0.00005
    assert [r["step"] for r in events] == list(range(0, stop + 1, 250))
    assert stop % 250 == 0
    assert last["tables"] == stop * 4
    assert last["query_targets"] == stop * 1024
    for r in events:
        assert r["training_precision"] == "bf16"
        assert r["tables"] == r["step"] * 4
        c = sum(t["context_windows"] for t in audit["schedule"]["training"][: r["tables"]]) * 768
        assert r["context_rows"] == c
        assert sum(t["count"] for t in r["metrics"].values()) == 64
        assert r["balanced_validation"]["tables"] == 96
        assert (
            r["training_loss"] is None
            if r["step"] == 0
            else math.isfinite(r["training_loss"]) and sum(r["training_counts"].values()) == 1000
        )
        assert all(math.isfinite(x) for x in r["balanced_validation"]["task"].values())
        b = r["balanced_validation"]
        assert len(b["cells"]) == 4
        for task, value in b["task"].items():
            assert math.isclose(value, mean(arm[task] for arm in b["cells"].values()))
        assert math.isclose(b["macro"], mean(b["task"].values()))
        t = r["attempt"]
        assert t["seconds"] > 0
        assert t["staging_seconds"] > 0
        assert 0 < t["peak_gib"] < 80
        if r["step"] > start:
            assert t["start_step"] == start
    fingerprint = reference_resume.check_state(dst, audit, stop)
    if full:
        status = "MEASURED"
        result = read(dst / "measurement.json")
        assert result["steps"] == stop == 2500
        assert result["tables"] == 10000
        assert result["query_targets"] == 2560000
        assert last["context_rows"] == sub["training_views"]["context_rows"]
        assert result["measured_tables"] == (stop - start) * 4
        assert result["status"] == status
        assert result["spec"] == spec
        assert result["fingerprint"] == fingerprint
        assert result["diagnostic_only"]
        assert result["schedule_sha256"] == sub["schedule_sha256"]
        assert "A100" in result["gpu"]
        _, _, meta = tabicl_transfer.load_run(dst)
        assert meta["spec"] == spec
        assert meta["fingerprint"] == fingerprint
        timing = "measurement"
    else:
        if stop > 0:
            next_audit = reference_resume.prepare(folder, ledger, spec)
            assert next_audit["continuation"]["fingerprint"] == fingerprint
            assert next_audit["continuation"]["step"] == stop
            assert next_audit["continuation"]["evidence_key"] == sub["evidence_key"]
            assert next_audit["context_parent"] == sub["context_parent"]
            modal_reference.plan_run(next_audit, revision, False)
        else:
            assert reference_reservation.initial_restart(folder, sub)
            assert fingerprint == spec["initial_fingerprint"]
        if "pause.json" in manifest:
            result = read(dst / "pause.json")
            assert result["stop_step"] == stop
            timing = "pause"
        elif not start or start < stop:
            result = last["attempt"]
            timing = "lower_bound"
        else:
            result = None
            timing = "unknown"
    if result and (not start or stop > start):
        assert result["start_step"] == start
        assert 0 < result["peak_gib"] < 80
        assert result["seconds"] >= last["attempt"]["seconds"]
        assert result["peak_gib"] >= last["attempt"]["peak_gib"]
        assert result["staging_seconds"] == last["attempt"]["staging_seconds"]
    return events, dict(
        condition=condition,
        start=start,
        step=stop,
        initial_equal=equal,
        timing=timing,
        **{k: result[k] if result else None for k in ("staging_seconds", "seconds", "peak_gib")},
    )


def timeline(args, condition, *, revision=REVISION):
    root = args.runs / ("paper-" + condition)
    attempts = []
    history = []
    previous = None
    for _ in range(10):
        attempt = read(root / "submission.json")
        start = history[-1]["step"] if history else 0
        if start:
            assert attempt["continuation"]["evidence_key"] == previous
        else:
            assert "continuation" not in attempt
        events, timing = verify(args, root, condition, start, revision=revision)
        if start:
            assert events[: len(history)] == history
        history = events
        attempts.append(timing)
        previous = attempt["evidence_key"]
        if timing["timing"] == "measurement":
            assert not (root / "continuation").exists()
            break
        root = root / "continuation"
    else:
        raise ValueError("incomplete condition")
    curve = []
    for event in history:
        scores = event["balanced_validation"]
        curve.append(
            dict(
                condition=condition,
                step=event["step"],
                training_loss=event["training_loss"],
                support=event["context_rows"],
                macro=scores["macro"],
                **{task: scores["task"][task] for task in ("binary", "multiclass", "regression")},
            )
        )
    return attempts, curve


def write_csv(path, records):
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=records[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def main(args):
    if not __debug__:
        raise RuntimeError("verification requires assertions")
    timings, curves = [], []
    for name in sorted(context_training.CONDITIONS):
        attempts, curve = timeline(args, name)
        print(name, len(attempts), curve[-1]["macro"], flush=True)
        timings.extend(attempts)
        curves.extend(curve)
    assert len(curves) == 44
    args.out.mkdir()
    write_csv(args.out / "context-timing.csv", timings)
    write_csv(args.out / "context-history.csv", curves)


if __name__ == "__main__":
    sys.addaudithook(no_network)
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("runs", "ledger", "dry", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    main(parser.parse_args())
