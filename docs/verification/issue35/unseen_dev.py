"""Check the sensitivity of development Skill to exact within-episode feature matches."""

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean

import numpy as np
import torch
from architecture35 import audit, evaluate, evidence, frozen
from mixture367 import tabicl_queries as queries
from unseen import novel

from r0.modules import comparison, model

HERE = Path(__file__).resolve().parent / "medium"


def selected_errors(view, labels, keep, answers):
    classes = list(view.classes)
    y = np.asarray(labels)[keep]
    p = np.asarray(answers["values"], dtype=np.float64)[keep]
    if classes:
        onehot = np.eye(len(classes))[[classes.index(t) for t in y]]
        error = float(np.mean(np.sum((p - onehot) ** 2, axis=1)))
    else:
        error = float(np.mean((p - y) ** 2) ** 0.5)
    simple = evaluate.constant(view.context_targets, classes, y)
    return evaluate.relative_skill(error, simple)


def run(base, tables, release=HERE):
    torch.set_num_threads(1)
    with (release / "identities.csv").open() as stream:
        checks = list(csv.DictReader(stream))
    evidence.check_snapshots(checks, audit.read(release / "survey.json")["steps"], "medium")
    specs = comparison.arena_panel(evaluate.PANEL)
    panels = []
    counts = defaultdict(Counter)
    for spec in specs:
        table = comparison.arena_table(tables, spec)
        view = table.episode.predictor_view()
        values = model.rank_values(model.pack(view, frozen.PACKING, torch.device("cpu")))
        keep = novel(values.unsqueeze(0), view.context_count).numpy()
        counts[view.task_type].update(
            datasets=1,
            queries=len(keep),
            unseen=int(keep.sum()),
            matched=int((~keep).sum()),
            any_match=int(not keep.all()),
            fully_matched=int(not keep.any()),
        )
        panels.append((table, view, keep))
    print("counts", counts, flush=True)
    results = []
    for check in checks:
        arm, seed, step = check["arm"], check["seed"], int(check["step"])
        if step == 0:
            continue
        folder = base / f"medium-muon-{arm}-{seed}-{step}"
        if frozen.sha(folder / "metrics.json") != check["scores_sha256"]:
            raise ValueError("different model or metrics")
        metrics = audit.read(folder / "metrics.json")
        evaluate.check_panel(metrics["rows"])
        raw = queries.read(folder / "queries.json", metrics["model"], check["queries_sha256"])
        scores = defaultdict(list)
        for (table, view, keep), r, report in zip(panels, raw, metrics["rows"], strict=True):
            original, answers = queries.dataset(table, None, saved=r)
            if evaluate.scores(table, original, answers) != report:
                raise ValueError("different original scores")
            truth = table.episode.query_targets
            full = selected_errors(view, truth, np.ones_like(keep), answers)
            if abs(full - report["skill"]) > 1e-10:
                raise ValueError("independent score differs")
            if keep.any():
                scores[view.task_type].append((full, selected_errors(view, truth, keep, answers)))
        if set(scores) != set(counts):
            raise ValueError("empty task")
        summary = [fmean(fmean(v[k] for v in group) for group in scores.values()) for k in (0, 1)]
        print(arm, seed, step, summary, flush=True)
        results.append(dict(arm=arm, seed=seed, step=step, all=summary[0], unseen=summary[1]))
    return dict(counts=counts, results=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval", type=Path, required=True)
    parser.add_argument("--tables", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--release", type=Path, default=HERE)
    args = parser.parse_args()
    values = run(args.eval, args.tables, args.release)
    with args.out.open("x") as stream:
        stream.write(json.dumps(values, sort_keys=True, allow_nan=False, indent=2) + "\n")
