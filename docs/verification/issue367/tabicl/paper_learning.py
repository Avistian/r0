"""Verify fresh starts, fixed evaluation rows, training prefixes and retained A100 evidence."""

import argparse
import hashlib
import json
import math
from decimal import Decimal
from pathlib import Path

import torch
from context_study import TASKS, read
from encoding_study import save
from mixture367 import mixture_schedule as schedules
from mixture367 import modal_reference, tabicl_train
from mixture367.reference_resume import digest as file_digest
from paired_audit import optimizer_steps
from verify_capacity import validation_steps

from r0.modules import model

PILOT = "paper-stage1-a100-200"
SEEDS = {"a": 36701, "b": 36702}


def name(steps, letter):
    if steps == "snapshot":
        return f"paper-v2-2500-{letter}-step-896"
    if steps == 0:
        return "initial/" + (PILOT if letter == "a" else "paper-v2-896-b")
    if steps == 200 and letter == "a":
        return PILOT
    return f"paper-v2-{steps}-{letter}"


def location(root, tag):
    """Keep earlier reservations and checkpoint evidence next to the completed run."""
    run = root.parent / tag
    while (run / "interrupted").is_dir():
        record = read(run / "submission.json")
        previous = run / "interrupted"
        run = run / "continuation"
        recovered = read(run / "submission.json")["continuation"]
        if (
            recovered["revision"] != record["revision"]
            or recovered["evidence_key"] != record["evidence_key"]
            or recovered["audit_sha256"] != record["audit_sha256"]
            or read(previous / "manifest.json")
            != {**recovered["files"], "audit.json": recovered["audit_sha256"]}
            or file_digest(previous / "audit.json") != recovered["audit_sha256"]
            or any(
                file_digest(previous / key) != expected
                for key, expected in recovered["files"].items()
            )
        ):
            raise ValueError("unmatched recovery evidence")
    return run


def comparable(actual, expected):
    if isinstance(expected, dict):
        return (
            isinstance(actual, dict)
            and actual.keys() == expected.keys()
            and all(comparable(actual[k], v) for k, v in expected.items())
        )
    return math.isclose(actual, expected, abs_tol=1e-4, rel_tol=1e-4)


def prefix(short, long):
    common = set(short) - {"training", "rejected"}
    if (
        set(short) != set(long)
        or any(short[key] != long[key] for key in common)
        or len(short["training"]) >= len(long["training"])
        or short["training"] != long["training"][: len(short["training"])]
    ):
        raise ValueError("the earlier run is not an exact prefix with the same held-out inputs")


def start(root, letter, spec, event):
    """Allow one initial evaluation per seed only after verifying weights and both panels."""
    initial = read(root / name(0, letter) / "validation.json")
    if (
        spec["seed"] != SEEDS[letter]
        or initial["step"] != 0
        or event["step"] != 0
        or event["training_loss"] is not None
        or initial["fingerprint"] != model.weight_fingerprint(tabicl_train.build(spec, "cpu"))
        or any(not comparable(event[k], initial[k]) for k in ("metrics", "balanced_validation"))
    ):
        raise ValueError("different initial state or step-zero scores")
    return initial["fingerprint"]


def retain(root, steps, letter, *, condition=None):
    tag = name(steps if condition is None else condition, letter)
    run = location(root, tag)
    plan = read(run / "schedule.json")
    spec = modal_reference.spec("paper-stage1" if steps == 200 else tag.removeprefix("paper-"))
    verified = read(root / f"{tag}-capacity.json")
    audit = read(root / f"{tag}-exposure.json")
    measurement = read(run / "measurement.json")
    history = list(map(json.loads, (run / "metrics.jsonl").read_text().splitlines()))
    first = start(root, letter, spec, history[0])
    expected = modal_reference.exposure(spec)
    digest = schedules.digest(plan)
    if (
        verified["measurement"] != measurement
        or measurement["spec"] != spec
        or measurement["status"] != "MEASURED"
        or not measurement["diagnostic_only"]
        or Decimal(verified["modeled_usd"]) >= 2
        or history != verified["history"]
        or verified["manifest"] != read(run / "manifest.json")
        or verified["manifest"]["metrics.jsonl"]
        != hashlib.sha256((run / "metrics.jsonl").read_bytes()).hexdigest()
        or history[-1]["step"] != steps
        or [e["step"] for e in history] != validation_steps(spec)
        or not comparable(history[-1]["balanced_validation"], verified["cpu_balanced"])
        or measurement["schedule_sha256"] != digest
        or measurement["fingerprint"] == first
        or audit["schedule_sha256"] != digest
        or audit["training_order"] != tabicl_train.training_order(plan["training"])
        or audit["steps_with_task"] != optimizer_steps(plan)
        or audit["queries"] != expected["query_targets"]
        or audit["tables"] != sum(audit["effective_tasks"].values())
        or audit["tables"] != expected["tables"]
        or any(measurement[k] != expected[k] for k in expected)
    ):
        raise ValueError("inconsistent evidence, schedule or timing")
    curve = []
    for event in history:
        score = event["balanced_validation"]
        if (
            score["tables"] != 96
            or set(score["task"]) != set(TASKS)
            or event["training_precision"] != spec["precision"]
            or event["tables"] != event["step"] * spec["batch"]
            or event["query_targets"] != event["tables"] * spec["queries"]
        ):
            raise ValueError("incomplete learning curve")
        curve.append(dict(step=event["step"], macro=score["macro"], **score["task"]))
    result = dict(
        revision=verified["revision"],
        initial=first,
        weights=measurement["fingerprint"],
        gpu=measurement["gpu"],
        precision=spec["precision"],
        optimizer=spec["optimizer"],
        modeled_usd=verified["modeled_usd"],
        seconds=measurement["seconds"],
        staging_seconds=measurement["staging_seconds"],
        peak_gib=measurement["peak_gib"],
        tables_per_second=measurement["tables_per_second"],
        exposure=audit,
        curve=curve,
        cpu_replay=verified["cpu_balanced"]["macro"],
    )
    if "start_step" in measurement:
        result["measured_after_step"] = measurement["start_step"]
        result["measured_tables"] = measurement["measured_tables"]
        result["attempts"] = 1 + len(run.relative_to(root.parent / tag).parts)
        result["modeled_total_usd"] = str(
            sum(
                Decimal(read(folder / "submission.json")["modeled_usd"])
                for folder in [run, *list(run.parents)[: result["attempts"] - 1]]
            )
        )
    if "snapshot_step" in spec:
        shot = verified["snapshot"]
        [event] = [e for e in history if e["step"] == spec["snapshot_step"]]
        if (
            shot["step"] != event["step"]
            or shot["fingerprint"] != event["snapshot_fingerprint"]
            or not comparable(shot["cpu_balanced"], event["balanced_validation"])
            or not 0 < verified["artifact_bytes"] < 2**30
        ):
            raise ValueError("inconsistent intermediate checkpoint")
        result["artifact_bytes"] = verified["artifact_bytes"]
        result["snapshot"] = dict(
            step=shot["step"], weights=shot["fingerprint"], cpu_replay=shot["cpu_balanced"]["macro"]
        )
    return result


def study(root, steps):
    cases = {}
    monitor = None
    for letter in SEEDS:
        shorter = None
        sizes = ([200] if letter == "a" else []) + [896]
        if steps == 2500:
            sizes.append(steps)
        for size in sizes:
            tag = name(size, letter)
            plan = read(location(root, tag) / "schedule.json")
            if shorter is not None:
                prefix(shorter, plan)
            shorter = plan
            current = schedules.digest(plan["balanced_validation"])
            if monitor is not None and current != monitor:
                raise ValueError("monitor changed between seeds")
            monitor = current
            cases[tag] = retain(root, size, letter)
    return dict(diagnostic_only=True, balanced_validation_sha256=monitor, runs=cases)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--steps", type=int, choices=(896, 2500), required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    save(args.out, study(args.root, args.steps))
