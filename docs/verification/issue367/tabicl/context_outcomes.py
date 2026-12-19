"""Recheck the context study against the same local questions before writing anonymous losses."""

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np
from compare_reference import IDENTITY, digest, official
from matched_metrics import describe
from mixture367 import context_training, modal_reference, tabicl_queries, tabicl_transfer
from mixture367.evaluate_arena import PANEL
from official_reference import dataset as reference_dataset
from official_reference import no_network
from view_comparisons import DOC, FIRST, LETTERS, SECOND, read

from r0.modules import comparison

PRIMARY = "202cf6d946a36d8e61209859a731640c0a1221ffad03d9ca293b70eeb6f53dca"
REPEAT = "4ac4d32e8554bc2c87f322df720266a39dc73f650b34ee7c6ea56d58a7b44be2"
REVISION = "f60ed03044ada02335951a1ecb897fedc2e7beb5"
POLICIES = ("fixed", "varied")


def data(path):
    return json.loads(path.read_bytes())


def original(root):
    primary = root / "matched-scores.json"
    repeat = root / "repeat/repeat-results.json"
    if digest(primary) != PRIMARY or digest(repeat) != REPEAT:
        raise ValueError("the primary or repeat result changed")
    main, study = data(primary), data(repeat)
    if (
        study["primary_sha256"] != PRIMARY
        or main["panel_sha256"] != study["panel_sha256"]
        or study["panel_sha256"] != digest(PANEL)
        or main["errors_sha256"] != FIRST
        or study["errors_sha256"] != SECOND
        or study["selected"] != "search"
    ):
        raise ValueError("different experiment or panel")
    rows, records, meta = official(root / "official/single", main)
    if meta["sha256"] != main["reports"]["released"]:
        raise ValueError("different released reference")
    cases = {"released": (rows, records)}
    for letter in LETTERS:
        label = "paper-v2-search-repeat-" + letter
        path = root / (label + "-dev.json")
        if digest(path) != study["reports"][label]["10000"]:
            raise ValueError("different starting predictor")
        cases["original_" + letter] = predictions(path, root / (label + "-private.json"))
    return cases


def predictions(summary, private, expected=None):
    report = data(summary)
    meta = {k: report[k] for k in ("spec", "fingerprint", "schedule_sha256", "extensions")}
    if (
        report["split"] != "development"
        or not report["diagnostic_only"]
        or report["panel_sha256"] != digest(PANEL)
        or len(report["rows"]) != 48
        or (expected is not None and meta != expected)
    ):
        raise ValueError("different split, report, or model")
    records = tabicl_queries.read(private, meta, report["private_sha256"])
    if len(records) != 48:
        raise ValueError("incomplete prediction file")
    return report["rows"], records


def extra(args, policy, letter, *, replacement_revision=None):
    family = "context" if replacement_revision is None else "new"
    key = f"v2-{family}-{policy}-{letter}"
    run = args.runs / ("paper-" + key)
    while (run / "continuation").is_dir():
        run = run / "continuation"
    expected = modal_reference.spec(key)
    seed = expected["seed"]
    name, pin, checks, _ = context_training.binding(expected)
    if name != key or ("training_bank" in expected) != (replacement_revision is not None):
        raise ValueError("different training bank")
    revision = REVISION if replacement_revision is None else replacement_revision
    _, _, metadata = tabicl_transfer.load_run(run)
    submission = data(run / "submission.json")
    result = data(run / "measurement.json")
    if (
        submission["revision"] != revision
        or submission["spec"] != expected
        or submission["context_checks"] != checks
        or submission["query_sha256"] != pin["queries"]
        or submission["support_sha256"] != pin[policy + "_support"]
        or metadata["schedule_sha256"] != pin[policy]
        or expected["initial_fingerprint"] != context_training.PINS[seed]["weights"]
        or metadata["spec"] != expected
        or result["status"] != "MEASURED"
        or result["steps"] != 2500
        or result["query_targets"] != 2560000
        or result["fingerprint"] != metadata["fingerprint"]
    ):
        raise ValueError("unexpected context trial")
    return predictions(
        args.scores / f"{key}-dev-1.json", args.scores / f"{key}-private-1.json", metadata
    )


def table_error(view, truth, prediction):
    y = np.asarray(prediction, dtype=float)
    if view.classes:
        target = np.eye(len(view.classes))[[view.classes.index(v) for v in truth]]
        if (y < 0).any() or not np.allclose(y.sum(1), 1.0, rtol=0, atol=1.0e-5):
            raise ValueError("invalid probabilities")
        return float(np.mean(np.square(y - target).sum(1)))
    return float(np.sqrt(np.mean(np.square(y - np.asarray(truth, dtype=float)))))


def diagnostic(view, truth, label, predicted, actual, rare):
    item = describe(truth, view.context_targets, predicted, actual)
    if rare:
        return label, item["rare_recall"], item["other_recall"], "", ""
    if not view.classes:
        return label, "", "", item["coverage90"], item["normalized_width90"]
    return None


def collect(tables, cases):
    panel = comparison.arena_panel(PANEL)
    first = read(DOC / "outcomes/errors.csv", FIRST)
    second = read(DOC / "context-catalog/repeat-errors.csv", SECOND)
    rows, diagnostics = [], []
    for i, (spec, a, b) in enumerate(zip(panel, first, second, strict=True)):
        table = comparison.arena_table(tables, spec)
        e = table.episode
        view, truth = e.predictor_view(), e.query_targets
        task = view.task_type
        n = len(view.context)
        counts = [view.context_targets.count(c) for c in view.classes]
        rare = len(counts) == 2 and 5 * min(counts) < n
        if not (a["number"] == b["number"] == str(i + 1) and a["task"] == b["task"] == task):
            raise ValueError("unmatched dataset")
        row = dict(number=i + 1, task=task, context=n, queries=len(truth), minority=int(rare))
        ref = cases["released"][1][i]
        for name, (metrics, records) in cases.items():
            raw, actual = records[i], metrics[i]
            if any(raw[k] != ref[k] for k in IDENTITY):
                raise ValueError("different panel, class mapping or query order")
            evaluate = reference_dataset if name == "released" else tabicl_queries.dataset
            replay, _ = evaluate(table, None, saved=raw)
            if replay != actual:
                raise ValueError("saved report does not match local rows")
            err = table_error(view, truth, raw["values"])
            expected = actual["error"]
            if not math.isclose(err, expected, abs_tol=1.0e-12, rel_tol=1.0e-10):
                raise ValueError(f"unmatched error on {i + 1} {name}")
            if name == "released" or name.startswith("original_"):
                old = a["released"] if name == "released" else b["repeat_" + name[-1]]
                if not math.isclose(float(old), expected, rel_tol=1.0e-12, abs_tol=1.0e-12):
                    raise ValueError("baseline changed")
            else:
                row[name] = expected
            obs = diagnostic(view, truth, name, raw, actual, rare)
            if obs is not None:
                diagnostics.append((i + 1, task, *obs))
        rows.append(row)
    if (
        len(rows) != 48
        or len({t.did for t in panel}) != 48
        or sum(r["queries"] for r in rows) != 40837
        or sum(r["minority"] for r in rows) != 16
        or sum(r["context"] == 3072 for r in rows) != 29
        or len(diagnostics) != 28 * len(cases)
    ):
        raise ValueError("unmatched census")
    return rows, diagnostics


def rebuild(args):
    cases = original(args.runs / "identity")
    for p in POLICIES:
        for letter in LETTERS:
            cases[p + "_" + letter] = extra(args, p, letter)
    rows, diagnostics = collect(args.tables, cases)
    save(args.out, rows, diagnostics, "context")
    print("verified", len(rows), "datasets", len(cases), "individual predictors")


def save(out, rows, diagnostics, prefix):
    out.mkdir()
    with (out / f"{prefix}-errors.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    with (out / f"{prefix}-diagnostics.csv").open("x", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(
            [
                "number",
                "task",
                "predictor",
                "minority_recall",
                "specificity",
                "coverage90",
                "width90",
            ]
        )
        writer.writerows(diagnostics)


if __name__ == "__main__":
    sys.addaudithook(no_network)
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("runs", "tables", "scores", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    rebuild(parser.parse_args())
