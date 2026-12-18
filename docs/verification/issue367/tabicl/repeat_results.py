"""Evaluate the follow-up draw independently of the completed six-condition ranking."""

import argparse
import csv
import hashlib
import io
import json
import sys
from pathlib import Path

import matched_freeze as freeze
import matched_metrics
import matched_rank as rank
import matched_scores as primary
import numpy as np
from compare_reference import estimate
from context_study import read
from encoding_study import skill
from mixture367 import typed_remote
from official_reference import no_network
from paper_learning import SEEDS


def choice(report, seal):
    decision = report["decision"]
    if (
        report["split"] != "development"
        or report["diagnostic_only"] is not True
        or report["frozen_primary"] is not None
        or report["seal"] != seal
        or decision["missing"]
        or set(decision["scores"]) != set(rank.NAMES)
        or len(decision["contrasts"]) != 15
        or decision["carry_forward"] not in freeze.NAMES
    ):
        raise ValueError("expected a complete primary comparison carrying forward a mixed draw")
    return decision["carry_forward"]


def contrasts(rows, control, original, repeat):
    rank.check_panel(rows)
    for x in (control, original, repeat):
        if x.shape != (2, 48) or not np.isfinite(x).all() or (np.abs(x) > 1).any():
            raise ValueError("expected two complete sets of per-dataset skill")
    delta = estimate(rows, repeat - control, by_task=True)
    below = [k for k, v in delta["task"].items() if np.mean(v) < -0.02 - 1e-14]
    return dict(
        vs_control=delta,
        vs_original=estimate(rows, repeat - original, by_task=True),
        below_guard=below,
        repeated_direction=not below and min(delta["per_seed"]) > 0,
    )


def errors(rows, actual, repeat):
    output = io.StringIO()
    writer = csv.writer(output, lineterminator="\n")
    writer.writerow(["number", "task", "repeat_a", "repeat_b"])
    for i, row in enumerate(rows):
        values = [float(actual[repeat, k, 10000][i]["error"]) for k in ("a", "b")]
        if not np.isfinite(values).all() or min(values) < 0:
            raise ValueError("unexpected loss")
        writer.writerow([i + 1, row["task"], *values])
    return output.getvalue().encode("ascii")


def verified_primary(root, repeat, expected):
    registration = typed_remote.read_decision(repeat)
    raw = (root / "matched-scores.json").read_bytes()
    errors = (root / "matched-scores.csv").read_bytes()
    if (
        hashlib.sha256(raw).hexdigest() != expected
        or registration["primary"] != expected
        or hashlib.sha256(errors).hexdigest() != registration["errors"]
        or json.loads(raw).get("errors_sha256") != registration["errors"]
    ):
        raise ValueError("unexpected primary study")
    return json.loads(raw)


def evaluate(args):
    report = verified_primary(args.root, args.repeat, args.study)
    mix = choice(report, args.seal)
    repeat = mix + "-repeat"
    names = (rank.CONTROL, mix, repeat)
    reference = read(args.reference)
    study = freeze.read_seal(args.root / "frozen", args.seal)
    ref, raw, blocks, files, facts = primary.evidence(
        args.root, reference, study, args.seal, names, repeat=(args.repeat, args.digest)
    )
    if report["panel_sha256"] != reference["panel_sha256"]:
        raise ValueError("different panel")
    for label, digest in files.items():
        if "-repeat-" not in label and digest != report["reports"][label]:
            raise ValueError("a primary report changed before replication")
    metrics = {}
    rows, actual = primary.replay(args.tables, reference, ref, raw, blocks, metrics=metrics)

    def scores(key, step):
        return np.stack([skill(actual[key, letter, step], "dev", rows) for letter in SEEDS])

    control, original, redraw = (scores(k, 10000) for k in names)
    for key, values in ((rank.CONTROL, control), (mix, original)):
        if rank.summarize(rows, values, control) != report["decision"]["scores"][key]:
            raise ValueError("primary score did not replay")
    details = matched_metrics.summarize(rows, metrics, names, SEEDS)
    data = errors(rows, actual, repeat)
    result = dict(
        split="development",
        diagnostic_only=True,
        frozen_primary=None,
        selected=mix,
        seeds=list(SEEDS.values()),
        primary_sha256=args.study,
        original_seal=args.seal,
        repeat_sha256=args.digest,
        panel_sha256=report["panel_sha256"],
        reports={k: v for k, v in files.items() if "-repeat-" in k},
        checks=facts[repeat],
        halfway=estimate(rows, scores(repeat, 5000), by_task=True),
        final=estimate(rows, redraw, by_task=True),
        followup=contrasts(rows, control, original, redraw),
        diagnostics=details[repeat],
        slices=rank.slice_effects(rows, redraw, control),
        errors_sha256=hashlib.sha256(data).hexdigest(),
    )
    with args.errors.open("xb") as f:
        f.write(data)
    freeze.write_new(args.out, result)
    print(mix, result["final"]["gain"], result["followup"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "repeat", "tables", "reference", "out", "errors"):
        parser.add_argument("--" + name, type=Path, required=True)
    for name in ("study", "seal", "digest"):
        parser.add_argument("--" + name, required=True)
    sys.addaudithook(no_network)
    evaluate(parser.parse_args())
