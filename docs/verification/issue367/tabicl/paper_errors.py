"""Separate discrimination, prediction spread and mean bias without fitting to real labels."""

import argparse
import math
from pathlib import Path
from statistics import fmean

import numpy as np
from compare_reference import IDENTITY, digest, official
from context_study import TASKS, read
from encoding_study import save
from mixture367 import tabicl_queries as queries
from mixture367.evaluate_arena import PANEL
from mixture367.tabicl_panel import relative_skill

from r0.modules import comparison


def auc(positive, scores):
    """Average over all positive and negative pairs, giving ties half credit."""
    other = np.sort(scores[~positive])
    left = np.searchsorted(other, scores[positive], side="left")
    right = np.searchsorted(other, scores[positive], side="right")
    if len(other) == 0 or len(left) == 0:
        raise ValueError("the two-class development split is missing a class")
    return float((left + right).mean() / (2 * len(other)))


def parts(truth, prediction, loss, classes):
    if classes:
        y = np.eye(len(classes))[[classes.index(t) for t in truth]]
        p = np.asarray(prediction, dtype=np.float64)
        mse = loss
    else:
        y = np.asarray(truth, dtype=np.float64)[:, None]
        p = np.asarray(prediction, dtype=np.float64)[:, None]
        mse = loss**2
    if y.shape != p.shape or not len(y):
        raise ValueError("prediction layout changed")
    centered_y = y - y.mean(0)
    centered_p = p - p.mean(0)
    variance = float(np.square(centered_y).sum() / len(y))
    if variance <= 0 or not math.isfinite(variance):
        raise ValueError("development targets have no measurable variation")
    bias2 = float(np.square((y - p).mean(0)).sum() / variance)
    spread = float(np.sqrt(np.square(centered_p).sum() / len(y) / variance))
    cross = float((centered_y * centered_p).sum() / len(y) / variance)
    # Exact decomposition in units of within-query variance. Use the
    # context constant for skill in the main report, never the query mean.
    if not math.isclose(
        1 + spread**2 - 2 * cross + bias2, mse / variance, abs_tol=1e-8, rel_tol=1e-8
    ):
        raise ValueError("predictions do not reproduce the saved loss")
    result = dict(
        normalized_mse=mse / variance,
        normalized_bias2=bias2,
        prediction_spread=spread,
        centered_alignment=(cross / spread if spread > 0 else 0.0),
    )
    if len(classes) == 2:
        result["auc"] = auc(y[:, 1] > 0, p[:, 1])
    return result


def scratch(root, name, pins):
    path = root / f"{name}-dev.json"
    private = root / f"{name}-private.json"
    if name.startswith("initial/"):
        path = root / name / "dev.json"
        private = path.with_name("private.json")
    data = read(path)
    if data["split"] != "development" or not data["diagnostic_only"] or digest(path) != pins[name]:
        raise ValueError("unverified development scores")
    meta = {
        k: data[k]
        for k in ("spec", "fingerprint", "schedule_sha256", "extensions", "step")
        if k in data
    }
    return data["rows"], queries.read(private, meta, data["private_sha256"])


def measurements(root, reference, tables, study):
    if study["split"] != "development" or study["frozen_primary"] is not None:
        raise ValueError("expected private development diagnostics")
    pins = study["reports"]
    rows, raw, meta = official(root / "official" / "single", reference)
    if meta["sha256"] != pins["released"]:
        raise ValueError("changed reference")
    cases = {"released": (rows, raw)}
    for name in pins:
        if name != "released":
            cases[name] = scratch(root, name, pins)
    panel = comparison.arena_panel(PANEL)
    if len(panel) != 48 or any(
        len(scores) != 48 or len(detail) != 48 for scores, detail in cases.values()
    ):
        raise ValueError("incomplete panel")
    results = {name: [] for name in cases}
    masks = []
    for i, descriptor in enumerate(panel):
        table = comparison.arena_table(tables, descriptor)
        episode = table.episode
        view = episode.predictor_view()
        expected = dict(
            did=descriptor.did,
            task=episode.task_type,
            source_sha256=episode.source_task_id,
            split_sha256=episode.episode_id,
            classes=list(view.classes),
            query_ids=list(view.query_ids),
        )
        control = reference["rows"][i]
        if any(control[key] != expected[key] for key in IDENTITY[:4]):
            raise ValueError("unmatched context constant")
        tags = [view.task_type]
        if view.task_type == "binary":
            n0 = sum(v == view.classes[0] for v in view.context_targets)
            n = len(view.context_targets)
            tags.append(
                "binary_minority_below_20pct" if min(n0, n - n0) < n * 0.2 else "binary_other"
            )
        masks.append(tags)
        for name, (scores, details) in cases.items():
            entry = details[i]
            if any(entry[k] != expected[k] for k in IDENTITY) or scores[i]["did"] != descriptor.did:
                raise ValueError("query or label identities differ")
            error = scores[i]["error"]
            values = parts(episode.query_targets, entry["values"], error, expected["classes"])
            values["skill"] = relative_skill(error, control["simple"])
            results[name].append(values)
        if (i + 1) % 8 == 0:
            print(f"decomposition={i + 1}/{len(panel)}", flush=True)
    return results, masks


def analyze(root, reference, tables, study):
    results, masks = measurements(root, reference, tables, study)

    def report(items, tag):
        group = [r for mask, r in zip(masks, items, strict=True) if tag in mask]
        if not group:
            raise ValueError("empty diagnostic slice")
        return {"datasets": len(group), **{k: fmean(r[k] for r in group) for k in group[0]}}

    tags = (*TASKS, "binary_minority_below_20pct", "binary_other")
    return dict(
        split="development",
        diagnostic_only=True,
        panel_sha256=study["panel_sha256"],
        summary={k: {t: report(items, t) for t in tags} for k, items in results.items()},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--tables", type=Path, required=True)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    save(args.out, analyze(args.root, read(args.reference), args.tables, read(args.study)))
