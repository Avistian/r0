"""Read the four paired GPU training traces. Exclude work lost at interruption."""

import argparse
import csv
import hashlib
import json
import math
import re
from collections import Counter
from pathlib import Path
from statistics import median

from course_runs import SEEDS, check_run

MIXES = ("blend", "more", "pair", "search")
CE = "cross_entropy"
PIN = "pinball_per_quantile"
STEP = re.compile(r"stage=training step=(\d+)/10000 (.+)")
MUST = {"grad_norm", "peak_gib", "loss", "elapsed"}


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def progress_lines(text):
    """Keep the original log digest and count immediately repeated, identical messages."""
    lines = []
    repeated = []
    for line in text.splitlines():
        if lines and line == lines[-1] and (match := STEP.fullmatch(line)):
            repeated.append(int(match[1]))
        else:
            lines.append(line)
    return "\n".join(lines), repeated


def parse(text, start, end):
    kept = {}
    abandoned = 0
    elapsed = peak = 0.0
    for line in text.splitlines():
        match = STEP.search(line)
        if not match:
            continue
        step = int(match[1])
        if not start < step <= 10000:
            raise ValueError("update outside attempted range")
        if step > end:
            abandoned += 1
            continue
        parts = match[2].split()
        row = {k: float(v) for k, v in (part.split("=") for part in parts)}
        if (
            len(row) != len(parts)
            or not MUST < row.keys() <= MUST | {CE, PIN}
            or not all(math.isfinite(v) and v >= 0 for v in row.values())
            or not peak <= row["peak_gib"] <= 80
            or not elapsed <= row["elapsed"]
            or step in kept
        ):
            raise ValueError("invalid or duplicate trace record")
        elapsed, peak = row["elapsed"], row["peak_gib"]
        kept[step] = row
    if list(kept) != [i for i in range(start + 1, end + 1) if i % 16 == 0 or i in (1, 5000)]:
        raise ValueError("incomplete or unordered progress lines")
    return kept, abandoned


def check_loss(row, classification, regression):
    counts = {CE: classification, PIN: regression}
    total = sum(counts.values())
    if not total or any((k in row) != bool(n) for k, n in counts.items()):
        raise ValueError("loss component mismatch")
    expected = sum(n * row[k] for k, n in counts.items() if n) / total
    # The log rounds both components and the combined mean to six decimal places.
    if not math.isfinite(expected) or not math.isclose(
        expected, row["loss"], abs_tol=0.00000101, rel_tol=0
    ):
        raise ValueError("inconsistent table loss")


def summarize(records):
    sampled = [r for r in records if r["step"] % 16 == 0]
    clipped = [r for r in sampled if r["grad_norm"] > 10]
    return dict(
        periodic=len(sampled),
        above_10=len(clipped),
        above_10_steps=[r["step"] for r in clipped],
        wide=sum(r["max_features"] > 64 for r in sampled),
        above_10_wide=sum(r["max_features"] > 64 for r in clipped),
        median_periodic=median(r["grad_norm"] for r in sampled),
        maximum_periodic=max(r["grad_norm"] for r in sampled),
        first=records[0]["grad_norm"],
        halfway=next(r["grad_norm"] for r in records if r["step"] == 5000),
        peak_logged_gib=max(r["peak_gib"] for r in records),
    )


def reconcile(training, index, events, curve, kept):
    if len(training) != 40000 or len(events) != 21:
        raise ValueError("incomplete training records")
    counts = Counter()
    for step in range(1, 10001):
        batch = training[4 * step - 4 : 4 * step]
        widths = []
        for record in batch:
            source = index[record["identity"]]
            if any(record[k] != source[k] for k in ("task_type", "sha256", "source_sha256")):
                raise ValueError("unmatched training index")
            counts[PIN if record["task_type"] == "regression" else CE] += 1
            widths.append(source["active"])
        if step in kept:
            row = kept[step]
            check_loss(row, counts[CE], counts[PIN])
            row.update(
                max_features=max(widths),
                classification_views=counts[CE],
                regression_views=counts[PIN],
            )
        if step % 500 == 0:
            event, point = events[step // 500], curve[step // 500]
            if (
                event["step"] != step
                or event["training_counts"] != counts
                or not math.isclose(
                    event["balanced_validation"]["macro"], point["macro"], abs_tol=1e-7
                )
            ):
                raise ValueError("different saved training window")
            training_mean = dict(event["training_means"], loss=event["training_loss"])
            check_loss(training_mean, counts[CE], counts[PIN])
            if step in kept and any(
                abs(kept[step][k] - v) > 0.00000051 for k, v in training_mean.items()
            ):
                raise ValueError("log does not match checkpoint loss")
            counts.clear()


def trace(root, mix, letter):
    key = f"v2-{mix}-{letter}"
    history = root / f"paper-{key}-learning-10000.json"
    run = read(history)
    check_run(run, mix, letter)
    folder = root.parent / f"paper-{key}"
    index = root / "selected" / mix / "index.json"
    index_sha = sha(index)
    rows = {r["identity"]: r for r in read(index)}
    if len(rows) != 10000:
        raise ValueError("incomplete training index")
    kept = {}
    skipped = 0
    logs = []
    repeated = []
    for i, part in enumerate(run["reservations"]):
        if i:
            folder /= "continuation"
        submitted = read(folder / "submission.json")
        spec = submitted["spec"]
        if (
            spec["graph_index"] != index_sha
            or spec["gradient_clip"] != 10
            or spec["interval"] != 500
            or spec["segment_steps"] != 5000
            or spec["seed"] != run["seed"]
            or submitted["schedule_sha256"] != run["schedule_sha256"]
            or submitted["revision"] != part["revision"]
            or submitted["segment"]["start_step"] != part["start"]
        ):
            raise ValueError("different submitted run")
        suffix = f"-r{i}" if i else ""
        log = root / "operations" / f"gpu-{key}{suffix}.log"
        raw = log.read_bytes()
        logs.append(hashlib.sha256(raw).hexdigest())
        lines, copies = progress_lines(raw.decode())
        repeated.extend(dict(segment=i + 1, step=step) for step in copies)
        batch, lost = parse(lines, part["start"], part["end"])
        skipped += lost
        for step, row in batch.items():
            kept[step] = dict(condition=mix, seed=run["seed"], segment=i + 1, step=step, **row)
    manifest = read(folder / "manifest.json")
    if (
        sha(folder / "metrics.jsonl") != manifest["metrics.jsonl"]
        or sha(folder / "schedule.json") != run["schedule_sha256"]
    ):
        raise ValueError("different checkpoint records")
    training = read(folder / "schedule.json")["training"]
    events = [json.loads(line) for line in (folder / "metrics.jsonl").read_bytes().splitlines()]
    reconcile(training, rows, events, run["curve"], kept)
    values = list(kept.values())
    result = summarize(values)
    if repeated:
        result["repeated_messages"] = repeated
    result.update(
        discarded_lines=skipped,
        log_sha256=logs,
        history_sha256=sha(history),
        metrics_sha256=manifest["metrics.jsonl"],
    )
    return result, values


def export(root, out, mixes=MIXES):
    runs = {}
    rows = []
    for name in mixes:
        for letter in SEEDS:
            runs[f"{name}-{letter}"], lines = trace(root, name, letter)
            rows.extend(lines)
    out.mkdir()
    path = out / "training-trace.csv"
    keys = [
        "condition",
        "seed",
        "segment",
        "step",
        "grad_norm",
        "max_features",
        "peak_gib",
        "elapsed",
        "loss",
        CE,
        PIN,
        "classification_views",
        "regression_views",
    ]
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)
    report = dict(diagnostic_only=True, csv_sha256=sha(path), runs=runs)
    (out / "training-trace.json").write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    export(args.root, args.out)
