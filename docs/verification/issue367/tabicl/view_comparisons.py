"""Reproduce the two-seed comparisons from anonymous development errors without any weights."""

import argparse
import csv
import hashlib
from pathlib import Path
from statistics import mean

import numpy as np

DOC = Path(__file__).parent
TASKS = ("binary", "multiclass", "regression")
LETTERS = ("a", "b")
FIRST = "365e7e6b586561622ab809a1c82cf9503c5a553a8592217fc77621563569c759"
SECOND = "95fd4b2684634b66c114b24b06927a5e02d029319ef0ef48a7a5f1ede80dea51"


def read(path, expected):
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"unmatched error file {path.name}")
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def scores(path, checksum, conditions):
    first = read(DOC / "outcomes/errors.csv", FIRST)
    original = read(DOC / "context-catalog/repeat-errors.csv", SECOND)
    trials = read(path, checksum)
    scores = {key: [] for key in ("original", "released", *conditions)}
    task = []
    for i, (a, b, c) in enumerate(zip(first, original, trials, strict=True), 1):
        if not (
            a["number"] == b["number"] == c["number"] == str(i)
            and a["task"] == b["task"] == c["task"]
        ):
            raise ValueError("unpaired datasets or tasks")
        task.append(a["task"])
        baseline = float(a["constant"])
        losses = dict(
            original=[b["repeat_" + letter] for letter in LETTERS], released=[a["released"]]
        )
        for name in conditions:
            losses[name] = [c[name + "_" + letter] for letter in LETTERS]
        for name, pair in losses.items():
            value = np.asarray(pair, dtype=float)
            if (
                baseline <= 0
                or not np.isfinite(baseline)
                or not np.isfinite(value).all()
                or (value < 0).any()
            ):
                raise ValueError("nonfinite or invalid errors")
            scores[name].append((baseline - value) / (baseline + value))
    if len(task) != 48 or [task.count(k) for k in TASKS] != [29, 7, 12]:
        raise ValueError("expected the original 48 datasets")
    return np.array(task), {k: np.asarray(v) for k, v in scores.items()}


def summarize(task, values):
    return np.stack([values[task == group].mean(0) for group in TASKS])


def comparison(task, delta, multiplicity, rng: np.random.Generator):
    by_task = summarize(task, delta)
    by_seed = by_task.mean(0)
    gain = float(mean(by_seed))
    draws = np.zeros(10000)
    task_intervals = {}
    for group in TASKS:
        matched = delta[task == group].mean(1)
        within = rng.choice(matched, size=(len(draws), len(matched))).mean(1)
        task_intervals[group] = np.quantile(within, (0.025, 0.975)).tolist()
        draws += within / 3
    tail = 0.025 / multiplicity
    low, high = np.quantile(draws, (tail, 1 - tail))
    eligible = gain >= 0.005 and min(by_seed) > 0 and min(by_task.mean(1)) >= -0.02
    return dict(
        gain=gain,
        interval=[float(low), float(high)],
        per_seed=by_seed.tolist(),
        task=by_task.mean(1).tolist(),
        task_intervals=task_intervals,
        meets_size_and_direction=bool(eligible),
        supported=bool(eligible and low > 0),
    )


def replay(path, checksum, conditions, pairs):
    tasks, results = scores(path, checksum, conditions)
    for name, values in results.items():
        by_task = summarize(tasks, values)
        print(name, "macro", round(float(by_task.mean()), 6), "tasks", by_task.mean(1).round(6))
    report = {}
    for left, right, count in pairs:
        key = left + " minus " + right
        delta = results[left] - results[right]
        stats = comparison(tasks, delta, count, np.random.default_rng(36709))
        report[key] = stats
        print(
            key,
            round(stats["gain"], 6),
            "interval",
            np.round(stats["interval"], 6),
            "seeds",
            np.round(stats["per_seed"], 6),
            "supported",
            stats["supported"],
        )
        for group, interval in stats["task_intervals"].items():
            print("  ", group, "unadjusted 95%", np.round(interval, 6))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--views", type=Path, default=DOC / "context-catalog/view-errors.csv")
    args = parser.parse_args()
    modes = ("ranks", "levels", "bins")
    replay(
        args.views,
        "f55ad6d8b565150ad16c802b4d71f0381c8767c298b5df667fafe4cf160ca104",
        modes,
        [(m, "original", 3) for m in modes] + [(m, "released", 1) for m in ("original", *modes)],
    )
