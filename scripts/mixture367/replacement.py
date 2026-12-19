"""An extra synthetic pass with new tasks. Preserve the two original weight parents."""

import hashlib
import os
import stat
import subprocess
from pathlib import Path

from . import context_training as context

TAG = "new-tables-367-v1"
PARENT_INDEX = "35d3d02d96e092df8e61f9416507edfd0e5d5e8ab702159a6a269fe12be4c778"
PARENTS = {
    36701: "d75e819b69ff8cc224bd9f6e2b0d46beb538daae07bbad2f09e2daebde1005f1",
    36702: "37bfeb64cd179d28403e34f0cd81bfdc45721e7e99b2a144cebc5edd2d42e494",
}
# The 104 earlier reservations are immutable, including unsuccessful calls.
LEDGER_PREFIX = (285699, "065a5397edf4b9b197874f56a95dff12452ebfdcb8e1c40f31ae18c5412fdbe4")

# Synthetic validation at the last update of each 10k parent. Both previous context
# schedules reproduced these aggregates at step zero. Keep the 5e-5 tolerance.
INITIAL = {
    36701: {
        "balanced_validation": {
            "cells": {
                "equal-weight": {
                    "binary": 0.056528348652429075,
                    "multiclass": 0.06632252756595808,
                    "regression": 0.46638632752344394,
                },
                "history": {
                    "binary": 0.5694721170393965,
                    "multiclass": 0.5312268706962272,
                    "regression": 0.5893226367007854,
                },
                "native": {
                    "binary": 0.6218209338338097,
                    "multiclass": 0.23586838945390473,
                    "regression": 0.4069682010927904,
                },
                "nine-wide": {
                    "binary": 0.7268272023904799,
                    "multiclass": 0.41352235269633253,
                    "regression": 0.6810510143624962,
                },
            },
            "macro": 0.4471097435006712,
            "source": {
                "equal-weight": 0.19641240124727702,
                "history": 0.563340541478803,
                "native": 0.4215525081268349,
                "nine-wide": 0.6071335231497695,
            },
            "tables": 96,
            "task": {
                "binary": 0.4936621504790288,
                "multiclass": 0.31173503510310563,
                "regression": 0.535932044919879,
            },
        },
        "metrics": {
            "binary": {"count": 5, "mean": 0.2520350284874439},
            "multiclass": {"count": 33, "mean": 0.485974591342931},
            "regression": {"count": 26, "mean": 0.28100210471322534},
        },
    },
    36702: {
        "balanced_validation": {
            "cells": {
                "equal-weight": {
                    "binary": 0.057947180519948294,
                    "multiclass": 0.06486190697226105,
                    "regression": 0.4695568720221946,
                },
                "history": {
                    "binary": 0.5623505881793581,
                    "multiclass": 0.523009387373381,
                    "regression": 0.5833626210305932,
                },
                "native": {
                    "binary": 0.6024827682176273,
                    "multiclass": 0.23819983277291823,
                    "regression": 0.40787747260465473,
                },
                "nine-wide": {
                    "binary": 0.7214244901258633,
                    "multiclass": 0.40288239059953596,
                    "regression": 0.6996309665549694,
                },
            },
            "macro": 0.4444655397477755,
            "source": {
                "equal-weight": 0.19745531983813466,
                "history": 0.5562408655277774,
                "native": 0.41618669119840007,
                "nine-wide": 0.6079792824267896,
            },
            "tables": 96,
            "task": {
                "binary": 0.48605125676069927,
                "multiclass": 0.30723837942952403,
                "regression": 0.540106983053103,
            },
        },
        "metrics": {
            "binary": {"count": 5, "mean": 0.24597333157435058},
            "multiclass": {"count": 33, "mean": 0.4869024768424431},
            "regression": {"count": 26, "mean": 0.28378424609450864},
        },
    },
}


def check_initial(seed, event):
    def agrees(expected, actual):
        if isinstance(expected, dict):
            return (
                type(actual) is dict
                and actual.keys() == expected.keys()
                and all(agrees(value, actual[key]) for key, value in expected.items())
            )
        if type(expected) is int:
            return type(actual) is int and actual == expected
        return type(actual) in (float, int) and abs(actual - expected) < 0.00005

    if not all(agrees(value, event.get(k)) for k, value in INITIAL[seed].items()):
        raise ValueError("unmatched initial validation on the original synthetic panels")


def condition(seed, policy):
    return f"v2-new-{policy}-{context.LETTERS[seed]}"


CONDITIONS = {
    condition(seed, policy): (f"v2-search-repeat-{letter}", policy)
    for seed, letter in context.LETTERS.items()
    for policy in context.LENGTHS
}
BUNDLE = {}
PINS = {}
AUDITS = {}


def archive():
    """Only this new synthetic publication can replace the original draw."""
    from . import typed_remote

    if not BUNDLE or BUNDLE.get("index") == PARENT_INDEX:
        raise ValueError("missing replacement bank")
    pin = typed_remote.validate_pins(BUNDLE)
    earlier = (typed_remote.PINS, *typed_remote.BLENDS.values(), *typed_remote.REPEATS.values())
    if any(
        old and (old["index"] == pin["index"] or old["archive"] == pin["archive"])
        for old in earlier
    ):
        raise ValueError("the replacement bank must have a distinct index and archive")
    return pin


def recipe(familiar):
    if familiar.get("graph_index") != PARENT_INDEX or "training_bank" in familiar:
        raise ValueError("different source for the new synthetic pass")
    return dict(familiar, training_bank=TAG, graph_index=archive()["index"])


def publication(spec):
    context.parent_spec(spec)
    return archive()


def tagged(record):
    spec = record.get("spec") or {}
    if "training_bank" not in record and "training_bank" not in spec:
        return False
    if (
        record.get("training_bank") != TAG
        or spec.get("training_bank") != TAG
        or not record.get("context_parent")
    ):
        raise ValueError("unmatched replacement bank markers")
    return True


def ledger_paths():
    from . import modal_probe

    fields = subprocess.check_output(
        ["git", "worktree", "list", "--porcelain", "-z"], cwd=modal_probe.ROOT
    ).split(b"\x00")
    paths = (
        Path(os.fsdecode(f[9:])) / modal_probe.LEDGER.relative_to(modal_probe.ROOT)
        for f in fields
        if f.startswith(b"worktree ")
    )
    # Worktrees can share their outputs directory. Keep direct file links detectable.
    return sorted({p.parent.resolve() / p.name for p in paths if p.exists() or p.is_symlink()})


def verify_ledger(stream):
    """Verify the descriptor under the existing lock before counting any reservations."""
    paths = ledger_paths()
    if len(paths) != 1:
        raise ValueError("expected one shared #367 ledger across all worktrees")
    actual = os.fstat(stream.fileno())
    size, checksum = LEDGER_PREFIX
    if (
        not stat.S_ISREG(actual.st_mode)
        or actual.st_nlink != 1
        or actual.st_uid != os.getuid()
        or Path(stream.name).is_symlink()
        or not os.path.samestat(actual, paths[0].lstat())
        or hashlib.sha256(os.pread(stream.fileno(), size, 0)).hexdigest() != checksum
    ):
        raise ValueError("wrong shared reservation ledger or historical charges")


def check_parents(entries):
    """Authenticate both original terminal reservations, even on the first new seed."""
    from . import context_probe, modal_reference
    from .mixture_schedule import digest

    for seed in context.LETTERS:
        spec = modal_reference.spec(condition(seed, "fixed"))
        keys = ("evidence_key", "revision", "schedule_sha256", "audit_sha256")
        parents = [row for row in entries if digest({k: row.get(k) for k in keys}) == PARENTS[seed]]
        if len(parents) != 1:
            raise ValueError("missing or duplicate original parent reservation")
        context_probe.parent_reference(spec, parents[0])


def admit(plan, prior, before, limit):
    """Charge up to six attempts. The original context study has a separate admission rule."""
    from decimal import Decimal

    if len(prior) >= 6:
        raise ValueError("six replacement attempts already reserved")
    cost = Decimal(plan["modeled_usd"])
    if not Decimal(0) < cost < Decimal(2):
        raise ValueError("replacement cost must be below two dollars")
    if not prior and before + 6 * cost > limit:
        raise ValueError("insufficient room for six replacement reservations")
    spec = plan["spec"]
    pin = PINS[plan["seed"]]
    policy = spec["context_policy"]
    if (
        plan.get("typed_archive_sha256") != archive()["archive"]
        or plan.get("read_only") != {}
        or plan.get("support_sha256") != pin[policy + "_support"]
        or plan.get("query_sha256") != pin["queries"]
        or any(row["typed_archive_sha256"] != plan["typed_archive_sha256"] for row in prior)
    ):
        raise ValueError("different replacement archive or observations")
    current = condition(plan["seed"], policy)
    started = {}
    for row in prior:
        name = condition(row["seed"], row["spec"]["context_policy"])
        started[name] = row["evidence_key"]
    if current in started and current != next(reversed(started)):
        raise ValueError("cannot restart an earlier completed condition")
    required = {name: key for name, key in started.items() if name != current}
    if plan.get("completed_new") != required:
        raise ValueError("all earlier conditions need completed terminal evidence")
    if policy == "fixed":
        return
    if not all(condition(seed, "fixed") in required for seed in context.LETTERS):
        raise ValueError("both completed fixed runs are required")
    completed_varied = any(condition(seed, "varied") in required for seed in context.LETTERS)
    if (
        not completed_varied
        and not plan.get("continuation")
        and (len(prior) > 4 or before + 2 * cost > limit)
    ):
        raise ValueError("insufficient room for both varied starts")


def completed_result(folder, ledger, revision):
    """Require a full local manifest, the original audit and a verified terminal checkpoint."""
    from . import collect_reference, context_probe, reference_resume, tabicl_transfer

    record, _ = collect_reference.reservation(folder, ledger)
    spec = record["spec"]
    seed = record["seed"]
    policy = spec.get("context_policy")
    name = condition(seed, policy)
    if (
        not tagged(record)
        or spec["seed"] != seed
        or name not in CONDITIONS
        or record["revision"] != revision
        or record["schedule_sha256"] != PINS[seed][policy]
        or record["query_sha256"] != PINS[seed]["queries"]
        or record["support_sha256"] != PINS[seed][policy + "_support"]
        or record["context_checks"] != AUDITS
        or record["typed_archive_sha256"] != archive()["archive"]
    ):
        raise ValueError(f"unmatched reservation for {name}")
    manifest = collect_reference.read(folder / "manifest.json")
    if not collect_reference.validate(manifest, record) or any(
        (folder / k).is_symlink() or reference_resume.digest(folder / k) != v
        for k, v in manifest.items()
    ):
        raise ValueError("missing or changed terminal artifacts")
    audit = collect_reference.read(folder / "audit.json")
    result = collect_reference.read(folder / "measurement.json")
    if (
        audit["spec"] != spec
        or context_probe.check(audit) != record["context_parent"]
        or audit.get("continuation") != record.get("continuation")
        or result["status"] != "MEASURED"
        or result["diagnostic_only"] is not True
        or result["spec"] != spec
        or result["steps"] != 2500
        or result["tables"] != 10000
        or result["start_step"] != audit.get("continuation", {}).get("step", 0)
        or result["measured_tables"] != (2500 - result["start_step"]) * spec["batch"]
        or result["query_targets"] != 2560000
        or result["schedule_sha256"] != record["schedule_sha256"]
        or result["fingerprint"] != reference_resume.check_state(folder, audit, 2500)
    ):
        raise ValueError("different final training result")
    _, schedule, evidence = tabicl_transfer.load_run(folder)
    if (
        schedule != audit["schedule"]
        or evidence["spec"] != spec
        or evidence["fingerprint"] != result["fingerprint"]
        or evidence["schedule_sha256"] != result["schedule_sha256"]
    ):
        raise ValueError("inference exports do not match the final result")
    return name, record["evidence_key"]


def verify_completed(args, plan):
    if not tagged(plan) or not args.execute_paid_run:
        if args.completed_new:
            raise ValueError("--completed-new is only for paid runs on new tables")
        return
    completed = {}
    for folder in args.completed_new or ():
        name, key = completed_result(folder, args.ledger, plan["revision"])
        if name in completed or key in completed.values():
            raise ValueError("duplicate completion evidence")
        completed[name] = key
    plan["completed_new"] = completed
