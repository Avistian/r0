"""Post-hoc minority decision check. Uses private predictions, never fits or selects a model."""

import argparse
import csv
from pathlib import Path
from statistics import fmean

import numpy as np
from architecture35 import audit, evaluate, evidence, frozen
from mixture367 import tabicl_queries as queries

from r0.modules import comparison

HERE = Path(__file__).resolve().parent / "medium"


def read(name, folder=HERE):
    with (folder / name).open() as stream:
        return list(csv.DictReader(stream))


def choices(context, classes, probabilities):
    """Make both decisions before inspecting any query labels."""
    counts = [context.count(k) for k in classes]
    index = int(np.argmin(counts))
    fraction = min(counts) / len(context)
    if len(classes) != 2 or not 0 < fraction < 0.2:
        raise ValueError("expected an imbalanced binary context")
    scores = np.asarray(probabilities)
    return classes[index], {
        "default": scores.argmax(axis=1) == index,
        "context": scores[:, index] > fraction,
    }


def run(base, tables, release=HERE):
    checks = read("identities.csv", release)
    step = audit.read(release / "survey.json")["steps"]
    evidence.check_snapshots(checks, step, "medium")
    specs = comparison.arena_panel(evaluate.PANEL)
    selected = {
        index: comparison.arena_table(tables, spec)
        for index, (spec, row) in enumerate(
            zip(specs, read(f"errors-{step}.csv", release), strict=True)
        )
        if row["imbalanced"] == "1"
    }
    if len(selected) != 16:
        raise ValueError("expected all 16 imbalanced datasets")
    default = {(r["arm"], r["seed"], r["step"]): r for r in read("minority.csv", release)}
    for check in checks:
        arm, seed, step = check["arm"], check["seed"], check["step"]
        if step == "0":
            continue
        folder = base / f"medium-muon-{arm}-{seed}-{step}"
        if frozen.sha(folder / "metrics.json") != check["scores_sha256"]:
            raise ValueError("different model or metrics")
        metrics = audit.read(folder / "metrics.json")
        raw = queries.read(folder / "queries.json", metrics["model"], check["queries_sha256"])
        decisions = {"default": [], "context": []}
        for index, table in selected.items():
            episode = table.episode
            _, record = queries.dataset(table, None, saved=raw[index])
            key, calls = choices(episode.context_targets, record["classes"], record["values"])
            positive = np.asarray(episode.query_targets) == key
            if not positive.any() or positive.all():
                raise ValueError("need both labels to measure recall and false positives")
            for rule, predicted in calls.items():
                decisions[rule].append(
                    (predicted[positive].mean(), predicted[~positive].mean(), predicted.mean())
                )
        for rule, values in decisions.items():
            recall, fpr, call_rate = map(fmean, zip(*values, strict=True))
            misses = sum(int(tpr == 0) for tpr, _, _ in values)
            if rule == "default":
                expected = default[arm, seed, step]
                if (
                    abs(recall - float(expected["recall"])) > 1e-12
                    or abs(1 - fpr - float(expected["majority_recall"])) > 1e-12
                    or misses != int(expected["no_hits"])
                ):
                    raise ValueError("different default decision")
            yield dict(
                step=step,
                arm=arm,
                seed=seed,
                rule=rule,
                datasets=len(values),
                recall=recall,
                false_positive_rate=fpr,
                positive_call_rate=call_rate,
                balanced_accuracy=(1 + recall - fpr) / 2,
                no_hits=misses,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval", type=Path, required=True)
    parser.add_argument("--tables", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--release", type=Path, default=HERE)
    args = parser.parse_args()
    evidence.write_csv(args.out, list(run(args.eval, args.tables, args.release)))
