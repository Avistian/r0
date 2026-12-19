"""Re-score saved development predictions on queries with no exact labeled input."""

import argparse
import math
import sys
from functools import partial
from pathlib import Path

import numpy as np
from compare_reference import IDENTITY, estimate, matched, official
from context_study import TASKS, read
from encoding_study import save
from mixture367.blend_schedule import VERSIONS
from mixture367.evaluate_arena import PANEL
from mixture367.tabicl_panel import relative_skill
from official_reference import no_network
from paper_errors import scratch
from row_matches import first_match
from source_effect import SEEDS, record

from r0.modules import comparison

MIXES = ("10000", "native45", "history-nine", "typed", "codes", *VERSIONS)


def constant(context, classes, n):
    if classes:
        probabilities = [context.count(t) / len(context) for t in classes]
        return np.tile(probabilities, (n, 1))
    return np.full(n, np.mean(context, dtype=np.float64))


def errors(truth, classes, predictions, keep):
    targets = (
        np.eye(len(classes))[[classes.index(t) for t in truth]]
        if classes
        else np.asarray(truth, dtype=np.float64)
    )
    p = np.asarray(predictions, dtype=np.float64)
    if p.shape != targets.shape or keep.shape != (len(p),) or keep.dtype != np.bool_:
        raise ValueError("unmatched prediction or input mask shape")
    squared = np.square(p - targets)
    if not np.isfinite(squared).all():
        raise ValueError("invalid query loss")
    if classes:
        squared = squared.sum(axis=1)

    def evaluate(x):
        return float(x.mean()) if classes else float(np.sqrt(x.mean()))

    return evaluate(squared), evaluate(squared[keep]) if keep.any() else None


def macro(rows, scores):
    if not rows or scores.shape[1] != len(rows):
        raise ValueError("missing development rows")
    groups = {t: [i for i, r in enumerate(rows) if r["task"] == t] for t in TASKS}
    if not all(groups.values()):
        raise ValueError("empty task after removing matches")
    return np.stack([scores[:, ids].mean(1) for ids in groups.values()]).mean(0).tolist()


def loader(root, scale, mixes, seal):
    """Keep the original reader for early runs and require the frozen plan for new blends."""
    if seal is None:
        if set(mixes).intersection(VERSIONS):
            raise ValueError("the new blends require their selection seal")
        return partial(record, root, scale)
    if scale != "paper":
        raise ValueError("the matched comparison requires paper-size runs")
    if set(mixes).difference(("10000", "typed", *VERSIONS)):
        raise ValueError("unexpected mix in the matched study")

    from matched_freeze import read_seal
    from matched_scores import training

    return partial(training, root, read_seal(root / "frozen", seal), seal)


def predictors(root, reference, scale, mixes, *, seal=None):
    """Load matched final checkpoints and link each private file to the scored run."""
    if (
        reference["frozen_primary"] is not None
        or len(mixes) != len(set(mixes))
        or "10000" not in mixes
    ):
        raise ValueError("expected a development comparison with the control")
    trained = loader(root, scale, mixes, seal)
    scores, records, meta = official(root / "official" / "single", reference)
    cases = {"released": (scores, records)}
    pins = {"released": meta["sha256"]}
    families = {"released": ["released"]}
    for mix in mixes:
        families[mix] = []
        for letter in SEEDS:
            label, training = trained(mix, letter)
            _, evidence = matched(root, label, reference, records)
            if (
                training["exports"][10000] != evidence["weights"]
                or training["schedule"] != evidence["schedule"]
            ):
                raise ValueError("different model or schedule")
            pins[label] = evidence["report_sha256"]
            cases[label] = scratch(root, label, pins)
            families[mix].append(label)

    return cases, pins, families


def study(root, reference, tables, scale, mixes, *, seal=None):
    cases, pins, families = predictors(root, reference, scale, mixes, seal=seal)
    prior = read(root / "row-matches-pilot.json")["real"]
    values = {k: [] for k in cases}
    remaining = []
    queries = dropped = 0
    panel = comparison.arena_panel(PANEL)
    for i, (spec, control) in enumerate(zip(panel, reference["rows"], strict=True)):
        episode = comparison.arena_table(tables, spec).episode
        view = episode.predictor_view()
        expected = dict(
            did=spec.did,
            task=view.task_type,
            source_sha256=episode.source_task_id,
            split_sha256=episode.episode_id,
            classes=list(view.classes),
            query_ids=list(view.query_ids),
        )
        if any(control[k] != expected[k] for k in IDENTITY[:4]):
            raise ValueError("original context differs")
        c = view.context_count
        keep = first_match(view)[c:] >= c
        y = episode.query_targets
        base = errors(y, view.classes, constant(view.context_targets, view.classes, len(y)), keep)
        if not math.isclose(control["simple"], base[0], rel_tol=1e-10, abs_tol=1e-12):
            raise ValueError("unmatched constant")
        queries += len(keep)
        dropped += int((~keep).sum())
        if keep.any():
            remaining.append(control)
        for k, (reported, raw) in cases.items():
            entry = raw[i]
            if any(expected[j] != entry[j] for j in IDENTITY):
                raise ValueError("unmatched query inputs")
            loss = errors(y, view.classes, entry["values"], keep)
            if not math.isclose(loss[0], reported[i]["error"], rel_tol=1e-10, abs_tol=1e-12):
                raise ValueError("original query score did not replay")
            if keep.any():
                values[k].append([relative_skill(a, b) for a, b in zip(loss, base, strict=True)])
    if (
        len(panel) != 48
        or prior["panel_sha256"] != reference["panel_sha256"]
        or dropped != prior["matches"]
        or queries != prior["queries"]
    ):
        raise ValueError("changed panel or query matches")
    groups = {k: np.asarray([values[label] for label in labels]) for k, labels in families.items()}
    result = {}
    for key, group in groups.items():
        full, only = group[:, :, 0], group[:, :, 1]
        item = dict(
            full=macro(remaining, full),
            unmatched=macro(remaining, only),
            change=estimate(remaining, only - full),
        )
        if key != "released":
            item["versus_released_unmatched"] = estimate(
                remaining, only - groups["released"][:, :, 1]
            )
        if key not in ("released", "10000"):
            item["versus_control_unmatched"] = estimate(remaining, only - groups["10000"][:, :, 1])
        result[key] = item
    return dict(
        split="development",
        diagnostic_only=True,
        scale=scale,
        panel_sha256=reference["panel_sha256"],
        datasets=len(remaining),
        total_queries=queries,
        excluded=dropped,
        unmatched_queries=queries - dropped,
        reports=pins,
        results=result,
        **({"seal": seal} if seal else {}),
    )


if __name__ == "__main__":
    sys.addaudithook(no_network)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--tables", required=True, type=Path)
    parser.add_argument("--scale", choices=["cpu", "paper"], required=True)
    parser.add_argument("--mixes", choices=MIXES, nargs="+", required=True)
    parser.add_argument("--seal", help="SHA-256 of the fixed matched study")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    result = study(
        args.root, read(args.reference), args.tables, args.scale, args.mixes, seal=args.seal
    )
    save(args.out, result)
