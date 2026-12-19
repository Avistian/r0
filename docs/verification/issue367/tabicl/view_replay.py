"""Recheck the three one-pass interventions on the original synthetic-only checkpoints."""

import argparse
import json
import math
import sys
import time
from pathlib import Path
from statistics import mean

import torch
from matched_metrics import describe
from mixture367 import context_training, tabicl_queries, tabicl_transfer
from mixture367.evaluate_arena import PANEL
from official_reference import no_network
from single_views import MODES, change
from view_comparisons import DOC, SECOND, read

from r0.modules import comparison


def check_run(run, letter):
    predictor, _, metadata = tabicl_transfer.load_run(run)
    pin = context_training.PINS[36701 if letter == "a" else 36702]
    if metadata["fingerprint"] != pin["weights"] or metadata["schedule_sha256"] != pin["schedule"]:
        raise ValueError("use the 10,000-step context redraw for the requested seed")
    predictor.eval()
    return predictor


@torch.inference_mode()
def measure(run, letter, tables, mode, *, saved=None):
    """No updates, predictor selection, averaging or exposure to query outcomes."""
    source = DOC / "context-catalog"
    original = read(source / "repeat-errors.csv", SECOND)
    trials = read(
        source / "view-errors.csv",
        "f55ad6d8b565150ad16c802b4d71f0381c8767c298b5df667fafe4cf160ca104",
    )
    model = check_run(run, letter)
    panel = comparison.arena_panel(PANEL)
    if len(panel) != 48 or (saved is not None and len(saved) != 48):
        raise ValueError("expected the frozen panel")
    recalls, other, widths = [], [], []
    total = changed = 0
    elapsed = 0.0
    for i, (spec, base, trial) in enumerate(zip(panel, original, trials, strict=True)):
        table = comparison.arena_table(tables, spec)
        e = table.episode
        view = e.predictor_view()
        began = time.monotonic()
        current = change(view, mode) if mode != "original" else view
        if current.query_ids != view.query_ids or current.classes != view.classes:
            raise ValueError("query or class order changed")
        if saved is not None:
            result = saved[i]
        else:
            result = dict(
                did=spec.did,
                task=e.task_type,
                source_sha256=e.source_task_id,
                split_sha256=e.episode_id,
                classes=list(view.classes),
                query_ids=list(view.query_ids),
                **tabicl_queries.predict(model, current),
            )
        elapsed += time.monotonic() - began
        row, checked = tabicl_queries.dataset(table, None, saved=result)
        if trial["task"] != row["task"] or trial["number"] != str(i + 1):
            raise ValueError("unmatched dataset")
        expected = float(
            base["repeat_" + letter] if mode == "original" else trial[mode + "_" + letter]
        )
        if not math.isclose(row["error"], expected, rel_tol=1e-8, abs_tol=1e-10):
            raise ValueError(f"unmatched error on dataset {i + 1}")
        counts = [view.context_targets.count(c) for c in view.classes]
        if len(counts) == 2 and 5 * min(counts) < view.context_count:
            metrics = describe(e.query_targets, view.context_targets, checked, row)
            recalls.append(metrics["rare_recall"])
            other.append(metrics["other_recall"])
        changed += int(current is not view)
        total += len(view.query_ids)
        widths.append(len(current.features))
        if (i + 1) % 8 == 0:
            print(f"seed={letter} mode={mode} matched={i + 1}/48", flush=True)
    if total != 40837 or len(recalls) != 16:
        raise ValueError("unmatched query or imbalance census")
    return dict(
        queries=total,
        changed=changed,
        mean_minority_recall=mean(recalls),
        mean_specificity=mean(other),
        max_width=max(widths),
        measured_seconds=elapsed if saved is None else None,
    )


if __name__ == "__main__":
    sys.addaudithook(no_network)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--letter", choices=("a", "b"), required=True)
    parser.add_argument("--tables", type=Path, required=True)
    parser.add_argument("--mode", choices=("original", *MODES), required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    print(json.dumps(measure(args.run, args.letter, args.tables, args.mode), allow_nan=False))
