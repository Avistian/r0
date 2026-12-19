"""Confirm the exact optimizer schedule, class order and physical coverage of every arm."""

import argparse
import sys
from collections import Counter
from pathlib import Path

import matched_freeze as freeze
from context_study import read
from matched_table import sha
from mixture367 import mixture_schedule as schedules
from mixture367 import modal_reference, tabicl_train, typed_remote, typed_schedule
from official_reference import no_network
from paired_audit import optimizer_steps


def signature(rows):
    return freeze.digest(
        [(r["slot"], r["task_type"], r.get("class_order"), r["window"]) for r in rows]
    )


def check(rows, expected, batch, interval):
    block = batch * interval
    if len(rows) % block or signature(rows) != expected:
        raise ValueError("unmatched task, class or window order")
    tasks = [
        "pinball_per_quantile" if r["task_type"] == "regression" else "cross_entropy" for r in rows
    ]
    return {
        str(j // batch): dict(Counter(tasks[j - block : j]))
        for j in range(block, len(tasks) + 1, block)
    }


def exposure(counts, views):
    checks = dict(
        tables=counts["windows"],
        context_rows=768 * counts["windows"],
        queries=counts["query_targets"],
    )
    for k in ("binary", "multiclass", "regression", "features"):
        checks[k] = 4 * counts[k]
    checks.update(
        wide_above_64=4 * counts["wide"],
        categorical_tables=4 * counts["typed"],
        categorical_features=4 * counts["categories"],
    )
    if checks["tables"] != 4 * counts["tables"] or any(views[k] != n for k, n in checks.items()):
        raise ValueError("different physical and packed exposure")


def check_repeat(folder, proof, name, digest):
    """Reconstruct the complete launch receipt from the local publication."""
    expected = dict(
        selected=name,
        primary=proof["primary_sha256"],
        errors=proof["errors_sha256"],
        selection=digest,
        seal=proof["source_seal"],
        replay=proof["replay_sha256"],
        original=proof["prior_index"],
        index=proof["populations"][name + "-repeat"]["index_sha256"],
    )
    if expected != typed_remote.read_decision(folder):
        raise ValueError("different decision and measured repeat")


def verified(root, key, name, letter, *, repeat=None, digest=None):
    """Check all transfer-independent invariants before reserving any new GPU time."""
    seal = freeze.read_seal(root / "frozen", key)
    if (repeat is None) != (digest is None):
        raise ValueError("the repeat folder and digest must be supplied together")
    source = root
    if repeat is not None:
        from context_population import certificate

        seal = certificate(repeat, seal, key, name, digest)
        check_repeat(repeat, seal, name, digest)
        key, source, name = digest, repeat, name + "-repeat"
    folder = source / "selected" / name
    pin = typed_remote.read_pins(source / f"{name}-pins.json")
    report = read(folder.parent / "audit.json")
    receipt = read(folder / "receipt.json")
    summary = report["populations"][name]
    condition = f"v2-{name}-{letter}"
    spec = modal_reference.spec(condition)
    index = seal["populations"][name]["index_sha256"]
    if (
        receipt["checks"] != freeze.digest(report)
        or report["seal"] != key
        or receipt["seal"] != key
        or pin["index"] != index
        or index != spec["graph_index"]
        or pin != typed_remote.condition_pins(condition)
        or summary["index_sha256"] != index
        or receipt["index_sha256"] != index
        or spec
        != dict(
            modal_reference.spec(f"v2-typed-{letter}"),
            graph_index=index,
            mixture=seal["populations"][name]["version"],
        )
        or summary["counts"] != receipt["accepted"]
        or receipt["validation_sha256"] != typed_schedule.MONITORS
    ):
        raise ValueError("different publication, training settings or verification")
    exposure(summary["counts"], summary["views"])
    plan = schedules.manifest(folder, spec)
    witness = read(root / f"paper-v2-typed-{letter}-windows.json")
    expected = seal["task_order_sha256"][str(spec["seed"])]
    counts = check(plan["training"], expected, spec["batch"], spec["interval"])
    steps = optimizer_steps(plan)
    if (
        counts != witness["training_counts"]
        or steps != witness["steps_with_task"]
        or witness["seed"] != spec["seed"]
        or witness["index_sha256"] != seal["original_index"]
    ):
        raise ValueError("different optimizer exposure")
    info = typed_remote.summary(plan, spec)
    return dict(
        diagnostic_only=True,
        seed=spec["seed"],
        index_sha256=index,
        publication_sha256=sha((folder / "receipt.json").read_bytes()),
        schedule_sha256=info["schedule_sha256"],
        training_order=tabicl_train.training_order(plan["training"]),
        physical=info["distinct_training_tables"],
        coverage=summary["views"],
        training_counts=counts,
        steps_with_task=steps,
    )


def save_windows(root, source, name, report):
    """Store the repeat receipt where both publication and trajectory checks look for it."""
    freeze.write_new(source / name, report)
    if source.resolve() != root.resolve():
        freeze.write_new(root / name, report)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--seal", required=True)
    ap.add_argument("--name", choices=freeze.NAMES, required=True)
    ap.add_argument("--repeat", type=Path)
    ap.add_argument("--digest")
    args = ap.parse_args()
    sys.addaudithook(no_network)
    source = args.repeat or args.root
    name = args.name + ("-repeat" if args.repeat else "")
    for letter in ("a", "b"):
        result = verified(
            args.root, args.seal, args.name, letter, repeat=args.repeat, digest=args.digest
        )
        save_windows(args.root, source, f"paper-v2-{name}-{letter}-windows.json", result)
        print(letter, result["schedule_sha256"])
