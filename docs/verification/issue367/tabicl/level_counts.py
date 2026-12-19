"""Audit generated category sizes on the four windows of each offline graph pilot table."""

import argparse
import csv
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path

import coverage_receipt as receipt
import level_coverage as levels
import level_pilot as pilot
import numpy as np
import torch
from mixture367 import tabicl_train, training_windows
from official_reference import no_network

from r0.modules import model


def decision(row, q):
    """Check which steps the logged proposal could have reached. Rejections have no payload."""
    reason = row["reason"]
    fields = {"request", "source_sha256", "reason"}
    if reason == "nonfinite_graph":
        if set(row) != fields:
            raise ValueError("screened a nonfinite graph")
        return
    fields.update(("active", "kept"))
    kept = row.get("kept", [])
    if (
        type(row.get("active")) is not int
        or row["active"] != len(kept)
        or any(type(j) is not int or not 0 <= j < q.width for j in kept)
        or sorted(set(kept)) != kept
    ):
        raise ValueError("invalid active features")
    low, high = pilot.coverage_policy.RANGES[q.band]
    if not low <= len(kept) <= high:
        if reason != "lost_width" or set(row) != fields:
            raise ValueError("inconsistent width")
        return
    if q.quarters and not any(q.levels[j] for j in kept):
        if reason != "no_categories" or set(row) != fields:
            raise ValueError("lost all categories")
        return
    allowed = {
        "constant_feature",
        "target_copy",
        "constant_target",
        "repeated_before_mask",
        "support_extreme_feature",
        "support_target_copy",
        "support_constant_target",
    }
    if q.rate:
        allowed.update(("missingness_absent", "constant_after_mask", "repeated_after_mask"))
    if q.classes:
        allowed.update(
            ("missing_context_class", "class_recode", "support_class_recode", "support_rare_class")
        )
    else:
        allowed.update(("affine_recode", "support_affine_recode", "filter_overflow"))
    if q.rare:
        allowed.add("minority_outside_range")
    observed = {"accepted", "unpredictable", "constant target", "constant features"}
    if q.hard and reason in observed | {"filter_overflow", "difficulty_outside_range"}:
        fields.add("difficulty")
        value = row.get("difficulty")
        if value is not None and (type(value) is not float or not math.isfinite(value)):
            raise ValueError("invalid difficulty")
        if (value is not None and pilot.coverage_policy.hard_enough(value)) == (
            reason == "difficulty_outside_range"
        ):
            raise ValueError("inconsistent difficulty decision")
        allowed.add("difficulty_outside_range")
    if reason in observed:
        fields.update(("pvalue", "identity"))
        p = row.get("pvalue")
        if (
            not re.fullmatch(r"[a-f0-9]{64}", row.get("identity", ""))
            or type(p) is not float
            or not 0 <= p <= 1
            or (p < 0.05) != (reason == "accepted")
            or (reason.startswith("constant ") and p != 1)
        ):
            raise ValueError("inconsistent predictability decision")
    if reason == "accepted":
        fields.update(("task_type", "vocabulary", "sha256", "size"))
        if row.get("task_type") != q.task or row.get("vocabulary") != "declared":
            raise ValueError("different accepted task")
        if not q.classes:
            fields.add("recheck")
    if reason not in allowed | observed or set(row) != fields:
        raise ValueError("invalid decision for request")


def timeline(path, digest, smoke):
    if pilot.sha(path) != digest:
        raise ValueError("unverified proposal log")
    head, *events = map(json.loads, path.read_bytes().splitlines())
    if head != pilot.header(smoke):
        raise ValueError("different pilot or environment")
    expected = []
    for pos, index in enumerate(pilot.positions(smoke)):
        names = list(pilot.MODES)
        expected.extend((index, m) for m in (reversed(names) if pos % 2 else names))
    if [(r["index"], r["mode"]) for r in events] != expected:
        raise ValueError("incomplete or changed order")
    seen, histories = {}, {}
    for event in events:
        index, mode, seconds = event["index"], event["mode"], event["seconds"]
        if type(seconds) not in (int, float) or not math.isfinite(seconds) or seconds < 0:
            raise ValueError("invalid generation time")
        rows = event["history"]
        pilot.last(mode, index, rows)
        for attempt, row in enumerate(rows):
            req = pilot.MODES[mode](index, attempt)
            decision(row, req)
            for field in ("source_sha256", "identity", "sha256"):
                origin = (req, field)
                if (value := row.get(field)) and seen.setdefault(value, origin) != origin:
                    raise ValueError("overlap between distinct proposals")
        if (
            pilot.MODES["reference"](index, 0) == pilot.MODES["expanded"](index, 0)
            and histories.setdefault(index, rows) != rows
        ):
            raise ValueError("unmatched repeat")
    return events


def measure(base, event, config):
    i, mode, rows = event["index"], event["mode"], event["history"]
    row = pilot.last(mode, i, rows)
    req = pilot.MODES[mode](i, len(rows) - 1)
    summary = dict(
        index=i,
        task=req.task,
        changed=int(pilot.MODES["expanded"](i, 0) != pilot.MODES["reference"](i, 0)),
        band=req.band,
        planned=sum(k > 32 for k in req.levels),
        attempts=len(rows),
        accepted=int(row is not None),
        seconds=event["seconds"],
    )
    if row is None:
        return summary
    file = base / "ready" / (row["identity"] + ".npz")
    if file.stat().st_size != row["size"] or pilot.sha(file) != row["sha256"]:
        raise ValueError("different accepted bytes")
    full, answers = tabicl_train.sample(base, row, 3072, 1024)
    x, y, sizes = receipt.restore(full, answers, row, req)
    cat = np.asarray(sizes) > 0
    missing = np.isnan(x[:3072])
    masked = bool(missing.any())
    checks = receipt.check_windows(full, answers)
    if (
        checks["windows"] != 4
        or checks["query_targets"] != 1024
        or bool(req.rate) != masked
        or bool(req.quarters) != bool(cat.any())
        or bool(missing[:, cat].any()) != (masked and bool(cat.any()))
        or (req.rare and checks["rare_windows"] != 4)
    ):
        raise ValueError("incorrect window coverage")
    if not req.classes:
        for repeat in [False, True] if req.hard else [True]:
            value = pilot.coverage_draw.difficulty(x[:3072], y[:3072], req.seed, repeat)
            if value != row["recheck" if repeat else "difficulty"]:
                raise ValueError("different regression check")
            if not repeat and (value is None or not pilot.coverage_policy.hard_enough(value)):
                raise ValueError("wrong difficulty band")
    counts = Counter()
    for view, _ in training_windows.views(full, answers, range(4)):
        result = levels.census(*levels.columns(view))
        packed = Counter()
        levels.exposure.tally(packed, view, config)
        if any(result[k] != packed[k] for k in levels.exposure.COLUMNS if k != "minority_under_20"):
            raise ValueError("different packed codes")
        counts.update(result)
    if counts["tables"] != 4 or counts["query_cells"] != counts["categorical_features"] * 256:
        raise ValueError("incomplete code census")
    return {**summary, **{k: counts[k] for k in levels.COUNTS}}


def run(folder, digest, out, smoke):
    torch.set_num_threads(1)
    config = model.LearnerConfig.a100(scale="small", max_features=512)
    records = timeline(folder / "requests.jsonl", digest, smoke)
    reports = {}
    for mode in pilot.MODES:
        current = [r for r in records if r["mode"] == mode]
        final = [pilot.last(mode, r["index"], r["history"]) for r in current]
        expected = {row["identity"] + ".npz" for row in final if row}
        base = folder / mode
        if {p.name for p in (base / "ready").iterdir()} != expected or not expected:
            raise ValueError("missing or unexpected files")
        report = []
        refused = Counter()
        for event in current:
            item = measure(base, event, config)
            report.append(item)
            refused.update(row["reason"] for row in event["history"] if row["reason"] != "accepted")
            if len(report) % 8 == 0:
                print(f"audited={len(report)} mode={mode}", flush=True)
        reports[mode] = report, refused
    out.mkdir()
    manifest = dict(smoke=smoke, log=digest, modes={})
    for mode, (rows, refused) in reports.items():
        dest = out / (mode + ".csv")
        fields = list(max(rows, key=len))
        with dest.open("x", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        manifest["modes"][mode] = dict(file=pilot.sha(dest), rejected=refused)
    path = out / "manifest.json"
    path.write_text(json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + "\n")
    print("verified", pilot.sha(path))


if __name__ == "__main__":
    sys.addaudithook(no_network)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, required=True)
    parser.add_argument("--digest", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    run(**vars(parser.parse_args()))
