"""Local-only development details for an apples-to-apples comparison of snapshots."""

import argparse
import json
import math
from collections import defaultdict
from functools import partial
from pathlib import Path
from statistics import fmean

import numpy as np
import torch
from graph_supply import dev_panel, on_track, review_rules

from . import paired


def diagnostics(context, classes, truth, prediction):
    """Use the context-only constant and one prediction per query, as in the 15k screen."""
    if classes:
        logits = np.asarray(prediction, dtype=np.float64)
        probs = np.exp(logits - np.logaddexp.reduce(logits, axis=1, keepdims=True))
        ids = np.asarray([classes.index(y) for y in truth])
        counts = np.asarray([context.count(y) for y in classes])
        y = np.eye(len(classes))[ids]
        loss = float(np.mean(np.sum((y - probs) ** 2, axis=1)))
        base = float(np.mean(np.sum((y - counts / len(context)) ** 2, axis=1)))
        choice = logits.argmax(axis=1)
        extra = dict(brier=loss, constant_brier=base)
        if len(classes) == 2:
            index = counts.argmin()
            rare = ids == index

            def recall(mask):
                return float(np.mean(choice[mask] == ids[mask])) if mask.any() else None

            extra.update(
                minority_recall=recall(rare),
                majority_recall=recall(~rare),
                imbalanced=bool(counts.min() / len(context) < 0.2),
            )
    else:
        choice = np.asarray(prediction, dtype=np.float64)
        y = np.asarray(truth, dtype=np.float64)
        loss = math.sqrt(float(np.mean((choice - y) ** 2)))
        base = math.sqrt(float(np.mean((np.mean(context, dtype=np.float64) - y) ** 2)))
        extra = {}
    if not (0 <= loss < math.inf and 0 < base < math.inf):
        raise ValueError("invalid skill inputs")
    return dict(
        skill=(base - loss) / (base + loss),
        constant_choice=bool(np.all(choice == choice[0])),
        **extra,
    )


def aggregate(rows):
    """Average two splits within one dataset and weight the three tasks equally."""
    groups = defaultdict(dict)
    for row in rows:
        key = row["task"], row["number"]
        k = row["split"]
        if k in groups[key] or key[0] not in review_rules.TASKS:
            raise ValueError("invalid development split")
        groups[key][k] = row
    if any(set(g) != set(review_rules.SPLITS) for g in groups.values()):
        raise ValueError("missing development split")

    def mean(task, metric, *, imbalanced=False):
        result = []
        for (t, _), group in groups.items():
            items = [
                r[metric]
                for r in group.values()
                if t == task
                and r.get(metric) is not None
                and (not imbalanced or r.get("imbalanced"))
            ]
            if items:
                result.append(fmean(items))
        return fmean(result) if result else None

    skills = {k + "_skill": mean(k, "skill") for k in review_rules.TASKS}
    if any(v is None or not -1 <= v <= 1 for v in skills.values()):
        raise ValueError("missing skill measurement")
    return dict(
        skill=fmean(skills.values()),
        **skills,
        binary_brier=mean("binary", "brier"),
        multiclass_brier=mean("multiclass", "brier"),
        minority_recall=mean("binary", "minority_recall"),
        majority_recall=mean("binary", "majority_recall"),
        imbalanced_recall=mean("binary", "minority_recall", imbalanced=True),
        defined_minority_splits=sum(r.get("minority_recall") is not None for r in rows),
        constant_classifier_splits=sum(
            r["constant_choice"] for r in rows if r["task"] != "regression"
        ),
        constant_regression_splits=sum(
            r["constant_choice"] for r in rows if r["task"] == "regression"
        ),
    )


def details(folder, sha):
    payload = json.loads((folder / "split-scores.json").read_bytes())
    original = json.loads((folder / "A.json").read_bytes())
    if (
        original["sha256"] != sha
        or payload["sha256"] != sha
        or on_track.file_digest(folder / "init.pt") != sha
    ):
        raise ValueError("changed local scorecard snapshot")
    scores = original["scores"]
    review_rules.validate(scores, "A")
    rows = payload["rows"]
    rebuilt = dev_panel.summarize(rows, "A")
    paired.check_fields(scores["by_task"], rebuilt["by_task"])
    return rows


def replay(folder, tables):
    """Also allow a frozen point whose aggregate predates the diagnostic."""
    from . import review, roc

    path = folder / "init.pt"
    sha = on_track.file_digest(path)
    if not (folder / "A.json").exists():
        review.score(path, "A", partial(roc.score, tables=tables))
    elif not (folder / "split-scores.json").exists():
        roc.score(path, sha, "A", tables=tables)
    rank = roc.read(folder, sha)
    values = aggregate(details(folder, sha))
    print(
        folder.name,
        json.dumps(
            dict(
                **values, binary_auc=rank["binary"]["auc"], multiclass_auc=rank["multiclass"]["auc"]
            ),
            allow_nan=False,
        ),
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--tables", type=Path, required=True)
    parser.add_argument("folders", type=Path, nargs="+")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    for folder in args.folders:
        replay(folder, args.tables)


if __name__ == "__main__":
    main()
