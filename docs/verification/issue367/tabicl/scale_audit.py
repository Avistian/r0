"""Freeze the selected terminal runs before evaluating the new synthetic training bank."""

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

import context_history as history
import context_outcomes as outcome
import context_results as old
import scale_results as fresh
from mixture367 import collect_reference, reference_reservation, replacement
from official_reference import no_network


def availability(args, revision):
    """Include every condition and reservation, even when a pair cannot be scored."""
    size, pin = replacement.LEDGER_PREFIX
    raw = args.ledger.read_bytes()
    if hashlib.sha256(raw[:size]).hexdigest() != pin or not raw.endswith(b"\n"):
        raise ValueError("unverified reservation ledger")
    by_name = {k: [] for k in replacement.CONDITIONS}
    seen = set()
    for entry in map(json.loads, raw[size:].splitlines()):
        if not replacement.tagged(entry):
            continue
        spec = entry["spec"]
        name = replacement.condition(entry["seed"], spec["context_policy"])
        if (
            entry["revision"] != revision
            or entry["seed"] != spec["seed"]
            or name not in by_name
            or entry["evidence_key"] in seen
            or len(seen) >= 6
        ):
            raise ValueError("different revision or invalid replacement attempts")
        seen.add(entry["evidence_key"])
        by_name[name].append(entry)
    result = {}
    for name, entries in by_name.items():
        path = args.runs / ("paper-" + name)
        attempts = []
        status = "absent"
        for row in entries:
            request = json.dumps(row, sort_keys=True, separators=(",", ":"), allow_nan=False)
            summary = {"request": hashlib.sha256(request.encode()).hexdigest()}
            if status == "complete":
                raise ValueError("extra attempt after completion")
            if any(
                reference_reservation.failed_spawn(p, row) for p in path.parent.glob("no-call-*")
            ):
                status = "refused"
            else:
                if path.is_symlink() or not (path / "submission.json").is_file():
                    raise ValueError("unresolved reservation")
                if collect_reference.read(path / "submission.json") != row:
                    raise ValueError("different submission")
                interrupted = path / "interrupted"
                if interrupted.is_symlink() or (
                    interrupted.exists()
                    and any((path / k).exists() for k in ("manifest.json", "measurement.json"))
                ):
                    raise ValueError("unresolved completion state")
                source = interrupted if interrupted.is_dir() else path
                record = collect_reference.read(source / "manifest.json")
                full = collect_reference.validate(record, row)
                if full != (source == path) or any(
                    (source / k).is_symlink() or history.sha(source / k) != v
                    for k, v in record.items()
                ):
                    raise ValueError("unresolved completion evidence")
                summary["manifest"] = history.sha(source / "manifest.json")
                status = "complete" if full else "interrupted"
                path = path / "continuation"
            attempts.append(dict(summary, status=status))
        if path.exists() or path.is_symlink():
            raise ValueError("unrecorded condition or continuation")
        result[name] = dict(status=status, attempts=attempts)
    return result


def complete(census, fixed_only):
    available = {name for name, rec in census.items() if rec["status"] == "complete"}
    missing = replacement.CONDITIONS.keys() - available
    if missing and (not fixed_only or any("-fixed-" in name for name in missing)):
        raise ValueError("incomplete pair for the requested comparison")
    if not missing and fixed_only:
        raise ValueError("cannot omit a complete Varied pair")
    return available


def freeze(args, revision, fixed_only):
    """Check all segments and timing records and link every pair to one paid revision."""
    if not __debug__:
        raise RuntimeError("verification requires assertions")
    if not re.fullmatch("[0-9a-f]{40}", revision) or revision == outcome.REVISION:
        raise ValueError("need the replacement training revision")
    proofs = {}
    timings, curves = [], []
    census = availability(args, revision)
    available = complete(census, fixed_only)
    for condition in sorted(available):
        attempts, curve = history.timeline(args, condition, revision=revision)
        if len(curve) != 11 or attempts[-1]["timing"] != "measurement":
            raise ValueError("incomplete replacement evidence")
        folder = args.runs / ("paper-" + condition)
        for _ in attempts[1:]:
            folder = folder / "continuation"
        name, _ = replacement.completed_result(folder, args.ledger, revision)
        if condition != name:
            raise ValueError("unexpected terminal condition")
        last = history.read(folder / "measurement.json")
        proofs[name] = dict(
            manifest=history.sha(folder / "manifest.json"),
            measurement=history.sha(folder / "measurement.json"),
            weights=last["fingerprint"],
            submission=history.sha(folder / "submission.json"),
            dry=history.sha(args.dry / (name + ".json")),
        )
        timings.extend(attempts)
        curves.extend(curve)
        print(name, "verified", len(attempts), "attempts", flush=True)
    if proofs.keys() != available or len(timings) > 6 or census != availability(args, revision):
        raise ValueError("different attempts or runs")
    manifest = dict(
        diagnostic_only=True,
        revision=revision,
        fixed_only=fixed_only,
        conditions=census,
        archive=replacement.archive(),
        runs=proofs,
    )
    return manifest, timings, curves


def publish(out, rows, diagnostics):
    baseline, new = [], []
    for r in diagnostics:
        (new if r[2].startswith("new_") else baseline).append(r)
    reference = old.read(old.ROOT / "context-diagnostics.csv", old.DIAG_SHA)
    expected = [
        tuple(r.values())
        for r in reference
        if r["predictor"] == "released" or r["predictor"].startswith("original_")
    ]
    if [tuple(map(str, r)) for r in baseline] != expected:
        raise ValueError("different reference diagnostics")
    outcome.save(out, rows, new, "scale")


def run(args):
    record, timings, curves = freeze(args, args.revision, args.fixed_only)
    if args.frozen is None:
        args.out.mkdir()
        history.write_csv(args.out / "scale-timing.csv", timings)
        history.write_csv(args.out / "scale-history.csv", curves)
        seal = args.out / "runs.json"
        seal.write_text(json.dumps(record, sort_keys=True, indent=2, allow_nan=False) + "\n")
        print("verified", history.sha(seal))
        return
    if history.sha(args.frozen) != args.digest or history.read(args.frozen) != record:
        raise ValueError("different training results since the freeze")
    cases = outcome.original(args.runs / "identity")
    for policy in outcome.POLICIES[: 1 if args.fixed_only else 2]:
        for letter in outcome.LETTERS:
            cases[f"new_{policy}_{letter}"] = outcome.extra(
                args, policy, letter, replacement_revision=args.revision
            )
    rows, diagnostics = outcome.collect(args.tables, cases)
    publish(args.out, rows, diagnostics)
    a, b = [history.sha(args.out / f"scale-{k}.csv") for k in ("errors", "diagnostics")]
    result = fresh.analyze(args.out, a, b)
    print("verified", a, b, result["preference"])


if __name__ == "__main__":
    sys.addaudithook(no_network)
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("runs", "ledger", "dry", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--fixed-only", action="store_true", help="Varied pair unavailable")
    for key in ("frozen", "scores", "tables"):
        parser.add_argument("--" + key, type=Path)
    parser.add_argument("--digest", help="SHA256 recorded before development scoring")
    args = parser.parse_args()
    if any([args.frozen, args.scores, args.tables, args.digest]) and not all(
        [args.frozen, args.scores, args.tables, args.digest]
    ):
        parser.error("evaluation needs --frozen, --digest, --scores and --tables together")
    run(args)
