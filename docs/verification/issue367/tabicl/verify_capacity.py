"""Recompute the bounded GPU probe's final validation on local CPU."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import torch
from mixture367 import mixture_schedule as schedules
from mixture367 import reference_resume
from mixture367.modal_reference import CONDITIONS, spec
from mixture367.tabicl_train import balanced_scores, evaluate, sample
from mixture367.tabicl_transfer import load_run


def read(path):
    return json.loads(path.read_bytes())


def validation_steps(settings):
    stop = settings["steps"]
    steps = set(range(0, stop, settings["interval"]))
    steps.add(stop)
    if "snapshot_step" in settings:
        steps.add(settings["snapshot_step"])
    return sorted(steps)


def check(run, pool, condition="nominal-v1"):
    settings = spec(condition)
    submission = read(run / "submission.json")
    measurement = read(run / "measurement.json")
    stop = measurement["steps"]
    partial = stop < settings["steps"]
    net, plan, meta = load_run(run, step=stop if partial else None)
    app = read(run / "app.json")
    assert app["revision"] == submission["revision"]
    assert meta["spec"] == settings == measurement["spec"] == submission["spec"]
    assert plan == schedules.manifest(pool, settings)
    assert meta["fingerprint"] == measurement["fingerprint"]
    assert measurement["status"] == ("SEGMENT_COMPLETE" if partial else "MEASURED")
    assert len(plan["training"]) == settings["steps"] * settings["batch"]
    assert measurement["tables"] == stop * settings["batch"]
    assert measurement["query_targets"] == measurement["tables"] * settings["queries"]
    assert submission["seed"] == settings["seed"]
    prior = submission.get("continuation")
    assert prior == read(run / "audit.json").get("continuation")
    start = prior["step"] if prior else 0
    if "segment_steps" in settings:
        span = reference_resume.segment(settings, start)
        assert span == submission["segment"]
        assert stop == span["end_step"]
        assert submission["updates"] == stop - start
    else:
        assert stop == submission["updates"] == settings["steps"]
    measured = measurement["tables"] - start * settings["batch"]
    assert measurement.get("start_step", 0) == start
    assert measured > 0
    assert measurement.get("measured_tables", measurement["tables"]) == measured
    assert math.isclose(measurement["tables_per_second"], measured / measurement["seconds"])
    assert len(plan["validation"]) == 64
    assert (
        meta["schedule_sha256"] == measurement["schedule_sha256"] == submission["schedule_sha256"]
    )
    assert (
        hashlib.sha256((run / "audit.json").read_bytes()).hexdigest() == submission["audit_sha256"]
    )
    assert read(run / "audit.json")["schedule"] == plan
    manifest = read(run / "manifest.json")
    bundles = (
        ("classification.npz", "regression.npz")
        if settings.get("separate_tasks")
        else ("inference.npz",)
    )
    for path in (
        "metrics.jsonl",
        "schedule.json",
        *bundles,
        "checkpoint.pt",
        "measurement.json",
    ):
        assert hashlib.sha256((run / path).read_bytes()).hexdigest() == manifest[path]
    events = list(map(json.loads, (run / "metrics.jsonl").read_text().splitlines()))
    assert [r["step"] for r in events] == [n for n in validation_steps(settings) if n <= stop]
    if prior:
        # A resumed segment includes the old events exactly once. Its elapsed
        # time and throughput cover only work after the copied checkpoint.
        index = validation_steps(settings).index(start)
        original = "".join(json.dumps(e, allow_nan=False) + "\n" for e in events[: index + 1])
        assert prior["files"]["metrics.jsonl"] == hashlib.sha256(original.encode()).hexdigest()
        assert prior["files"]["schedule.json"] == manifest["schedule.json"]
        assert prior["evidence_key"] != submission["evidence_key"]
        assert all(
            manifest[name] == value
            for name, value in prior["files"].items()
            if name.startswith("step-")
        )
    assert events[-1]["query_targets"] == measurement["query_targets"]
    result = dict(
        revision=app["revision"],
        measurement=measurement,
        width=max(
            r["active"]
            for r in (read(pool / "index.json") if "graph_index" in settings else plan["training"])
        ),
        history=events,
        modeled_usd=submission["modeled_usd"],
        measured_after_step=start,
        manifest=manifest,
        **replay(net, plan, settings, pool, events[-1]),
    )
    if "snapshot_step" in settings:
        step = settings["snapshot_step"]
        [event] = [e for e in events if e["step"] == step]
        for bundle in bundles:
            path = f"step-{step}/{bundle}"
            assert hashlib.sha256((run / path).read_bytes()).hexdigest() == manifest[path]
        size = sum((run / file).stat().st_size for file in manifest)
        assert size < 2**30
        earlier, same, details = load_run(run, step=step)
        assert same == plan
        assert details["fingerprint"] == event["snapshot_fingerprint"] != meta["fingerprint"]
        result["artifact_bytes"] = size
        result["snapshot"] = dict(
            step=step,
            fingerprint=details["fingerprint"],
            **replay(earlier, same, settings, pool, event),
        )
    return result


def replay(net, plan, settings, pool, event):
    print(f"replaying step={event['step']}", flush=True)

    def example(row):
        return sample(pool, row, settings["context"], settings["queries"])

    def validation():
        for i, row in enumerate(plan["validation"], 1):
            yield example(row)
            if i % 8 == 0:
                print(f"validation={i}/64", flush=True)

    cpu = evaluate(net, validation())
    gpu = event["metrics"]
    assert set(cpu) == set(gpu) == {"binary", "multiclass", "regression"}
    for task in cpu:
        assert cpu[task]["count"] == gpu[task]["count"]
        if not math.isclose(cpu[task]["mean"], gpu[task]["mean"], abs_tol=1e-4, rel_tol=1e-4):
            raise ValueError(f"{task} CPU replay differs from saved GPU scores")
    result = dict(cpu=cpu)
    if "balanced_validation" in plan:
        done = 0

        def balanced_example(row):
            nonlocal done
            if done % 8 == 0:
                print(f"balanced={done}/96", flush=True)
            done += 1
            return example(row)

        balanced = balanced_scores(net, plan["balanced_validation"], balanced_example)
        print(f"balanced={done}/96", flush=True)
        expected = event["balanced_validation"]
        assert expected["tables"] == balanced["tables"] == done == 96
        for arm, metrics in balanced["cells"].items():
            for task, metric in metrics.items():
                if not math.isclose(
                    metric, expected["cells"][arm][task], abs_tol=1e-4, rel_tol=1e-4
                ):
                    raise ValueError(f"{arm} {task} CPU replay differs from saved GPU scores")
        for task, metric in balanced["task"].items():
            assert math.isclose(metric, expected["task"][task], abs_tol=1e-4, rel_tol=1e-4)
        assert math.isclose(balanced["macro"], expected["macro"], abs_tol=1e-4, rel_tol=1e-4)
        result["cpu_balanced"] = balanced
    return result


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
