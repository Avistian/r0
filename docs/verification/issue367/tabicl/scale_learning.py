"""Link every charged segment, retained checkpoint, training count and CPU replay."""

import argparse
import json
from decimal import Decimal
from pathlib import Path

from context_study import TASKS, read
from encoding_study import save
from mixture367 import mixture_schedule as schedules
from mixture367 import modal_reference, reference_reservation, reference_resume, tabicl_train
from paper_learning import SEEDS, comparable, start
from verify_capacity import validation_steps

# Independent native and vectorized FP32 starting weights, reproduced by
# replay_initial.py from the two seeds without loading either checkpoint.
INITIAL = {
    36701: (
        "7b5fe70c6ed5a862102cec730b24b1081c874fb08f3e5e5053716f7286dd28a9",
        "df93b371c2635bb38340f12002f1a508abbad79cc68f66a81a46f294f7964452",
    ),
    36702: (
        "b4b592393c562e9637f4f810c45be882bece8f1fbcf5f07b0260d72d1cbc9f30",
        "55b0fdb1ec07ce529f2c64be59bf837c711eee8d868786c79c5c744cc4852a94",
    ),
}


def tag(condition, step):
    base = f"paper-{condition}"
    return base if step == modal_reference.spec(condition)["steps"] else f"{base}-step-{step}"


def trajectory(events, prior, spec, counts, stop):
    if (
        events[: len(prior)] != prior
        or len(events) <= len(prior)
        or [e["step"] for e in events] != [s for s in validation_steps(spec) if s <= stop]
        or events[-1]["step"] != stop
    ):
        raise ValueError("the saved curve diverged across reservations")
    result = []
    for event in events:
        step = event["step"]
        score = event["balanced_validation"]
        if (
            event["tables"] != step * spec["batch"]
            or event["query_targets"] != event["tables"] * spec["queries"]
            or event["training_counts"] != (counts[str(step)] if step else {})
            or event["training_precision"] != spec["precision"]
            or score.get("tables") != 96
            or set(score["task"]) != set(TASKS)
        ):
            raise ValueError("incomplete or inconsistent history")
        result.append(dict(step=step, macro=score["macro"], **score["task"]))
    return result


def confirmed(root, condition, run, history, span):
    end = span["end_step"]
    measurement = read(run / "measurement.json")
    verified = read(root / f"{tag(condition, end)}-capacity.json")
    cpu = verified["cpu_balanced"]
    manifest = read(run / "manifest.json")
    if (
        verified["measurement"] != measurement
        or history != verified["history"]
        or verified["manifest"] != manifest
        or end != history[-1]["step"]
        or measurement["start_step"] != span["start_step"]
        or measurement["steps"] != end
        or not comparable(cpu, history[-1]["balanced_validation"])
        or any(reference_resume.digest(run / k) != v for k, v in manifest.items())
    ):
        raise ValueError("changed segment or CPU evidence")
    keys = (
        "fingerprint",
        "gpu",
        "measured_tables",
        "staging_seconds",
        "seconds",
        "tables_per_second",
        "peak_gib",
    )
    return dict(cpu_replay=cpu["macro"], **{k: measurement[k] for k in keys})


def failed_submissions(run, entries, plan, seen, *, initial_only=False):
    """Include the full reservation even when the provider rejected the call."""
    audit = plan["audit_sha256"]
    attempts = [entry for entry in entries if entry.get("audit_sha256") == audit]
    failures = []
    for path in sorted(run.parent.glob("no-call-*")):
        entry = read(path / "submission.json")
        if entry["audit_sha256"] != audit:
            continue
        key = entry["evidence_key"]
        if (
            not reference_reservation.failed_spawn(path, entry)
            or attempts.count(entry) != 1
            or any(entry[k] != v for k, v in plan.items())
            or key in seen
        ):
            raise ValueError("unverified failed submission")
        failures.append(dict(start=plan["segment"]["start_step"], modeled_usd=entry["modeled_usd"]))
        seen.add(key)
    # A verified zero-step restart uses the same audit again. Wait until the
    # first productive reservation to reconcile every key with that audit.
    keys = {record["evidence_key"] for record in attempts}
    if not keys or len(keys) != len(attempts) or (not initial_only and not keys <= seen):
        raise ValueError("unaccounted reservation for this training segment")
    return failures


def zero_restart(folder, audit, raw, initial):
    """Check that the charged attempt saved only the verified initial weights and history."""
    manifest = read(folder / "manifest.json")
    if (
        folder.name != "interrupted"
        or "continuation" in audit
        or not read(folder.parent / "call.json")["call_id"].startswith("fc-")
        or (folder / "audit.json").read_bytes() != raw
        or set(manifest) != {"audit.json", "schedule.json", "checkpoint.pt", "metrics.jsonl"}
        or any(reference_resume.digest(folder / name) != v for name, v in manifest.items())
    ):
        raise ValueError("unverified initial checkpoint for restart")
    saved = reference_resume.check_state(folder, audit, 0)
    if saved != initial and (initial, saved) != INITIAL.get(audit.get("spec", {}).get("seed")):
        raise ValueError("unverified initial weights for restart")
    return saved


def check_retained(run, prior, events, parent, child):
    """A preemption before the next checkpoint must leave the entire parent intact."""
    if (
        not read(run / "call.json")["call_id"].startswith("fc-")
        or events != prior
        or not prior
        or prior[-1]["step"] != parent["step"]
        or any(parent[k] != child[k] for k in ("files", "fingerprint", "step"))
    ):
        raise ValueError("unverified retained checkpoint after preemption")


def study(root, ledger, condition, stop):
    settings = modal_reference.spec(condition)
    if stop <= 0 or stop > settings["steps"] or stop % settings["segment_steps"]:
        raise ValueError("expected an exported segment boundary")
    letter = condition.split("-")[-1]
    inputs = read(root / f"paper-{condition}-windows.json")
    entries = list(map(json.loads, ledger.read_text().splitlines()))
    run = root.parent / f"paper-{condition}"
    receipts = []
    failures = []
    seen = set()
    prior = []
    expected = None
    budget = Decimal(0)
    while True:
        planned = (run / "measurement.json").is_file()
        folder = run if planned else run / "interrupted"
        submission = read(run / "submission.json")
        key = submission["evidence_key"]
        app = read(run / "app.json")
        revision = app["revision"]
        audit = read(folder / "audit.json")
        plan, raw = modal_reference.plan_run(audit, revision, True)
        if (
            submission not in entries
            or sum(r.get("evidence_key") == key for r in entries) != 1
            or any(submission[k] != v for k, v in plan.items())
            or not 0 < Decimal(plan["modeled_usd"]) < 2
            or key in seen
            or audit["spec"] != settings
            or audit["training_views"] != inputs["coverage"]
            or audit["schedule_sha256"] != inputs["schedule_sha256"]
            or audit["schedule_sha256"] != schedules.digest(audit["schedule"])
            or tabicl_train.training_order(audit["schedule"]["training"])
            != inputs["training_order"]
            or inputs["seed"] != SEEDS[letter]
            or raw != (folder / "audit.json").read_bytes()
            or (expected is not None and audit != expected)
            or (expected is None and "continuation" in audit)
            or (receipts and revision != receipts[0]["revision"])
        ):
            raise ValueError("unmatched submission, preflight or checkpoint parent")
        seen.add(key)
        budget += Decimal(plan["modeled_usd"])
        events = list(map(json.loads, (folder / "metrics.jsonl").read_text().splitlines()))
        step = events[-1]["step"]
        span = plan["segment"]
        initial_only = not planned and step == 0 and span["start_step"] == 0
        if "continuation" in audit or plan.get("context_repeat"):
            failures.extend(failed_submissions(run, entries, plan, seen, initial_only=initial_only))
        if initial_only:
            if prior and events != prior:
                raise ValueError("different initial history")
            trajectory(events, [], settings, inputs["training_counts"], 0)
            saved = zero_restart(folder, audit, raw, start(root, letter, settings, events[0]))
            receipts.append(
                dict(
                    revision=revision,
                    start=0,
                    end=0,
                    planned=False,
                    initial_only=True,
                    initial_checkpoint=saved,
                    modeled_usd=plan["modeled_usd"],
                )
            )
            # The next reservation starts from the same verified preflight and seed.
            expected = audit
            prior = events
            run = run / "continuation"
            continue
        if not planned and 0 < step == span["start_step"] < span["end_step"] <= stop:
            # prepare verifies the ledger, manifest and actual checkpoint before comparison.
            expected = reference_resume.prepare(run, ledger, settings)
            check_retained(run, prior, events, audit["continuation"], expected["continuation"])
            receipts.append(
                dict(
                    revision=revision,
                    start=step,
                    end=step,
                    planned=False,
                    retained_only=True,
                    modeled_usd=plan["modeled_usd"],
                )
            )
            run = run / "continuation"
            continue
        if not span["start_step"] < step <= span["end_step"] <= stop:
            raise ValueError("invalid or unproductive reservation")
        curve = trajectory(events, prior, settings, inputs["training_counts"], step)
        receipt = dict(
            revision=revision,
            start=span["start_step"],
            end=step,
            planned=planned,
            modeled_usd=plan["modeled_usd"],
        )
        if planned:
            receipt.update(confirmed(root, condition, run, events, span))
        receipts.append(receipt)
        if step == stop and planned:
            break
        if not planned and step == span["end_step"]:
            raise ValueError("missing inference export at boundary")
        expected = reference_resume.prepare(run, ledger, settings)
        prior = events
        run = run / "continuation"
    initial = start(root, letter, settings, events[0])
    exports = [r["fingerprint"] for r in receipts if r["planned"]]
    if len(set(exports + [initial])) != 1 + stop // settings["segment_steps"]:
        raise ValueError("missing or duplicate weights")
    budget += sum(Decimal(item["modeled_usd"]) for item in failures)
    return dict(
        diagnostic_only=True,
        seed=settings["seed"],
        condition=condition,
        steps=stop,
        total_steps=settings["steps"],
        initial=initial,
        modeled_total_usd=str(budget),
        schedule_sha256=inputs["schedule_sha256"],
        balanced_validation_sha256=schedules.digest(audit["schedule"]["balanced_validation"]),
        reservations=receipts,
        rejected_submissions=failures,
        curve=curve,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--ledger", type=Path, required=True)
    windows = [
        key for key in modal_reference.CONDITIONS if "segment_steps" in modal_reference.spec(key)
    ]
    parser.add_argument("--condition", choices=windows, required=True)
    parser.add_argument("--stop", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    save(args.out, study(args.root, args.ledger, args.condition, args.stop))
