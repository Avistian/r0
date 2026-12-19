"""Freeze the selected terminal runs before evaluating the new synthetic training bank."""

import argparse
import json
import re
import sys
from pathlib import Path

import context_history as history
import context_outcomes as outcome
import context_results as old
import scale_results as fresh
from mixture367 import replacement
from official_reference import no_network


def freeze(args, revision, fixed_only):
    """Check all segments and timing records and link every pair to one paid revision."""
    if not __debug__:
        raise RuntimeError("verification requires assertions")
    if not re.fullmatch("[0-9a-f]{40}", revision) or revision == outcome.REVISION:
        raise ValueError("need the replacement training revision")
    proofs = {}
    timings, curves = [], []
    for condition in sorted(replacement.CONDITIONS):
        if fixed_only and "-varied-" in condition:
            continue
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
    if len(proofs) != (2 if fixed_only else 4) or len(timings) > 6:
        raise ValueError("different attempts or runs")
    manifest = dict(
        diagnostic_only=True,
        revision=revision,
        fixed_only=fixed_only,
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
