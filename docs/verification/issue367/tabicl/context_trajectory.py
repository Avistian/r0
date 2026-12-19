"""Audit 5000 to 10000 updates on the original six recipes and corrected repeat."""

import argparse
import csv
import hashlib
import sys
from pathlib import Path

import numpy as np
from view_comparisons import DOC, FIRST, LETTERS, SECOND, TASKS, comparison, read, scores, summarize

KEYS = ("10000", "typed", "blend", "more", "pair", "search", "search-repeat")
PATH = DOC / "context-catalog/halfway-errors.csv"
EXPECTED = "f5c538be37446f4c712dfccb24e81f55fea00c33250d3b43f3937e34714fa175"


def export(root, tables, path):
    """Use only the digest-checked development reports and read predictions independently."""
    from compare_reference import IDENTITY, digest
    from context_outcomes import data, original
    from mixture367 import tabicl_queries
    from mixture367.evaluate_arena import PANEL
    from official_reference import no_network

    from r0.modules import comparison as arena

    sys.addaudithook(no_network)
    start = original(root)
    first = data(root / "matched-scores.json")
    repeat = data(root / "repeat/repeat-results.json")
    reports = {**first["reports"], **repeat["reports"]}
    runs = {}
    for key in KEYS:
        for seed in LETTERS:
            name = f"paper-v2-{key}-{seed}"
            pair = []
            for step in (5000, 10000):
                base = name + ("-step-5000" if step == 5000 else "")
                src = root / (base + "-dev.json")
                raw = root / (base + "-private.json")
                if digest(src) != reports[name][str(step)]:
                    raise ValueError("different saved development report")
                report = data(src)
                if (
                    report.get("step", 10000) != step
                    or report["spec"]["steps"] != 10000
                    or report["spec"]["seed"] != 36701 + LETTERS.index(seed)
                    or report["panel_sha256"] != digest(PANEL)
                    or report["split"] != "development"
                    or not report["diagnostic_only"]
                    or len(report["rows"]) != 48
                ):
                    raise ValueError("different checkpoint, split or panel")
                meta = {
                    k: report[k]
                    for k in ("spec", "fingerprint", "schedule_sha256", "extensions", "step")
                    if k in report
                }
                records = tabicl_queries.read(raw, meta, report["private_sha256"])
                if len(records) != 48:
                    raise ValueError("expected a full set of predictions")
                pair.append(report)
                runs[key, seed, step] = report, records
            if any(
                pair[0][field] != pair[1][field]
                for field in ("spec", "schedule_sha256", "extensions")
            ):
                raise ValueError("unmatched checkpoints")
    rows = []
    baselines = read(DOC / "outcomes/errors.csv", FIRST)
    redraw = read(DOC / "context-catalog/repeat-errors.csv", SECOND)
    for i, (spec, last, redrawn) in enumerate(
        zip(arena.arena_panel(PANEL), baselines, redraw, strict=True)
    ):
        table = arena.arena_table(tables, spec)
        view = table.episode.predictor_view()
        ref = start["released"][1][i]
        rare = (
            view.task_type == "binary"
            and min(view.context_targets.count(c) for c in view.classes) * 5 < view.context_count
        )
        d = dict(
            number=i + 1,
            task=view.task_type,
            long=int(view.context_count == 3072),
            rare=int(rare),
            categorical=int(any(f.kind == "categorical" for f in view.features)),
            missing=int(any(None in row.values for row in view.context)),
            narrow=int(len(view.features) <= 64),
        )
        for (key, letter, step), (report, records) in runs.items():
            raw = records[i]
            row, _ = tabicl_queries.dataset(table, None, saved=raw)
            if row != report["rows"][i] or any(raw[k] != ref[k] for k in IDENTITY):
                raise ValueError("different saved questions or answers")
            if step == 5000:
                d[key + "_" + letter] = row["error"]
            else:
                earlier = (
                    redrawn["repeat_" + letter]
                    if key == "search-repeat"
                    else last[key + "_" + letter]
                )
                if row["error"] != float(earlier):
                    raise ValueError("different final loss")
        rows.append(d)
    if sum(len(r["query_ids"]) for r in start["released"][1]) != 40837:
        raise ValueError("missing questions")
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print("verified", len(rows), len(runs), hashlib.sha256(path.read_bytes()).hexdigest())


def analyze(path=PATH):
    task, earlier = scores(path, EXPECTED, KEYS)
    final_task, later = scores(DOC / "outcomes/errors.csv", FIRST, KEYS[:-1])
    if not np.array_equal(task, final_task):
        raise ValueError("unmatched tasks")
    later["search-repeat"] = earlier["original"]
    report = {}
    for key in KEYS:
        first, last = earlier[key], later[key]
        diff = last - first
        report[key] = dict(
            half=float(summarize(task, first).mean()),
            end=float(summarize(task, last).mean()),
            both=int(np.all(diff > 0, axis=1).sum()),
            **comparison(task, diff, 1, np.random.default_rng(36709)),
        )
    items = read(path, EXPECTED)
    flags = {
        name: np.asarray([int(row[name]) for row in items], dtype=bool)
        for name in ("rare", "long", "narrow", "missing", "categorical")
    }
    groups = {
        "long": flags["long"],
        "short": ~flags["long"],
        "complete-narrow": flags["narrow"] & ~flags["missing"],
        "wide-or-missing": ~flags["narrow"] | flags["missing"],
        "complete": ~flags["missing"],
        "missing": flags["missing"],
        "narrow": flags["narrow"],
        "wide": ~flags["narrow"],
        "categorical": flags["categorical"],
        "numeric": ~flags["categorical"],
        "rare": flags["rare"],
        "other-binary": (task == "binary") & ~flags["rare"],
        "multiclass": task == "multiclass",
        "regression": task == "regression",
    }
    weights = np.array([1.0 / (len(TASKS) * int((task == name).sum())) for name in task])
    original = later["search-repeat"]
    growth = (original - earlier["search-repeat"]).mean(1)
    gap = (earlier["released"] - original).mean(1)
    portions = {}
    for name, mask in groups.items():
        w = weights * mask
        portions[name] = dict(
            count=int(mask.sum()), weight=float(w.sum()), gain=float(w @ growth), gap=float(w @ gap)
        )
    for split in (
        ("long", "short"),
        ("complete-narrow", "wide-or-missing"),
        ("complete", "missing"),
        ("narrow", "wide"),
        ("categorical", "numeric"),
        ("rare", "other-binary", "multiclass", "regression"),
    ):
        if not np.all(sum(groups[k].astype(int) for k in split) == 1):
            raise ValueError("groups must partition the 48 datasets")
    return report, portions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--halfway", type=Path, default=PATH)
    sub = parser.add_subparsers(dest="action")
    private = sub.add_parser(
        "export", help="Reconstruct losses locally from 28 saved prediction files"
    )
    for name in ("root", "tables", "out"):
        private.add_argument("--" + name, type=Path, required=True)
    parsed = parser.parse_args()
    if parsed.action == "export":
        export(parsed.root, parsed.tables, parsed.out)
        return
    report, portions = analyze(parsed.halfway)
    print("recipe, 5k, 10k, gain, lower, upper, seed A, seed B, improved on both")
    for label, row in report.items():
        values = [row["half"], row["end"], row["gain"], *row["interval"], *row["per_seed"]]
        print(label, *(f"{v:.6f}" for v in values), row["both"])
    print("group, datasets, weight, contribution to gain, contribution to gap")
    for label, row in portions.items():
        print(label, row["count"], *(f"{row[k]:.6f}" for k in ("weight", "gain", "gap")))


if __name__ == "__main__":
    main()
