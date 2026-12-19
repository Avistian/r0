"""Reproduce the two-control diagnostic lesson from local, verified query records."""

import argparse
import sys
from pathlib import Path

import matched_scores as scores
from encoding_study import save


def control(root, reference, tables):
    names = (scores.matched_rank.CONTROL,)
    ref, raw, blocks, _, _ = scores.evidence(root, reference, None, None, names)
    if {k[0] for k in blocks} != set(names):
        raise ValueError("unexpected control cohort")
    metrics = {}
    rows, _ = scores.replay(tables, reference, ref, raw, blocks, metrics=metrics)
    scores.matched_rank.check_panel(rows)
    return dict(
        report=scores.matched_metrics.summarize(rows, metrics, names, scores.SEEDS),
        contrasts=scores.matched_metrics.differences(rows, metrics, names, scores.SEEDS),
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--tables", type=Path, required=True)
    ap.add_argument("--reference", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    sys.addaudithook(scores.no_network)
    save(args.out, control(args.root, scores.read(args.reference), args.tables))
