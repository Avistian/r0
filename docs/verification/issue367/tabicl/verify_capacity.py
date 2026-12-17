"""Recompute the bounded GPU probe's final validation on local CPU."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import torch
from mixture367 import mixture_schedule as schedules
from mixture367.modal_reference import CONDITIONS, spec
from mixture367.tabicl_train import evaluate, sample
from mixture367.tabicl_transfer import load_run


def read(path):
    return json.loads(path.read_bytes())


def check(run, pool, condition="nominal-v1"):
    settings = spec(condition)
    net, plan, meta = load_run(run)
    submission = read(run / "submission.json")
    measurement = read(run / "measurement.json")
    app = read(run / "app.json")
    assert app["revision"] == submission["revision"]
    assert meta["spec"] == settings == measurement["spec"] == submission["spec"]
    assert plan == schedules.manifest(pool, settings)
    assert meta["fingerprint"] == measurement["fingerprint"]
    assert measurement["status"] == "MEASURED"
    assert measurement["query_targets"] == 819200
    assert measurement["tables"] == 800
    assert measurement["steps"] == 200
    assert len(plan["validation"]) == 64
    assert (
        meta["schedule_sha256"] == measurement["schedule_sha256"] == submission["schedule_sha256"]
    )
    assert (
        hashlib.sha256((run / "audit.json").read_bytes()).hexdigest() == submission["audit_sha256"]
    )
    assert read(run / "audit.json")["schedule"] == plan
    manifest = read(run / "manifest.json")
    for path in (
        "metrics.jsonl",
        "schedule.json",
        "inference.npz",
        "checkpoint.pt",
        "measurement.json",
    ):
        assert hashlib.sha256((run / path).read_bytes()).hexdigest() == manifest[path]
    events = list(map(json.loads, (run / "metrics.jsonl").read_text().splitlines()))
    assert [r["step"] for r in events] == list(range(0, 201, 50))
    assert events[-1]["query_targets"] == measurement["query_targets"]

    def validation():
        for i, row in enumerate(plan["validation"], 1):
            yield sample(pool, row, 3072, 1024)
            if i % 8 == 0:
                print(f"validation={i}/64", flush=True)

    cpu = evaluate(net, validation())
    gpu = events[-1]["metrics"]
    assert set(cpu) == set(gpu) == {"binary", "multiclass", "regression"}
    for task in cpu:
        assert cpu[task]["count"] == gpu[task]["count"]
        if not math.isclose(cpu[task]["mean"], gpu[task]["mean"], abs_tol=1e-4, rel_tol=1e-4):
            raise ValueError(f"{task} CPU replay differs from saved GPU scores")
    return dict(
        revision=app["revision"],
        measurement=measurement,
        cpu=cpu,
        width=max(r["active"] for r in plan["training"]),
        history=events,
        modeled_usd=submission["modeled_usd"],
        manifest=manifest,
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--condition", choices=CONDITIONS, default="nominal-v1")
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--pool", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    report = check(args.run, args.pool, args.condition)
    with args.out.open("x") as stream:
        print(json.dumps(report, indent=2, allow_nan=False), file=stream)
