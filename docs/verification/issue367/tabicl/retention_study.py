"""Recheck the lookup controls and compare category capacity at fixed weights."""

import argparse
import math
from collections import Counter
from pathlib import Path

import numpy as np
from compare_reference import digest
from context_study import read
from encoding_study import save
from mixture367 import tabicl_panel as panel
from panel_study import checked
from paper_learning import SEEDS

LABELS = (*SEEDS, "released")
DOC = Path(__file__).parent


def audit(root, name, control):
    path = root / f"retention-{name}.json"
    report = read(path)
    released = name == "released"
    if (
        not report["diagnostic_only"]
        or report["released_through_r0"] != released
        or report["panel_sha256"] != control["panel_sha256"]
        or (not released and report["fingerprint"] != control["fingerprint"])
    ):
        raise ValueError("unmatched weights or diagnostic panel")
    previous = checked(control, control["fingerprint"])
    subset = [r for r in previous if r["family"] in ("lookup-8", "lookup-320")]
    counts = Counter()
    for before, row in zip(subset, report["rows"], strict=True):
        settings = {"original_32", "relevant_32"}
        if row["family"] == "lookup-320":
            settings.update(("original_all", "relevant_all"))
        expected = panel.relative_skill(before["loss"], before["constant"])
        if (
            any(row[k] != before[k] for k in ("task", "family", "identity"))
            or set(row["scores"]) != settings
            or not all(-1 <= v <= 1 for v in row["scores"].values())
            or (
                not released
                and not math.isclose(expected, row["scores"]["original_32"], abs_tol=1e-8)
            )
            or row["queries"] != panel.QUERIES
            or not 0 <= row["pooled"] <= row["queries"]
        ):
            raise ValueError("unexpected identity, vocabulary or replay loss")
        counts[row["family"]] += row["pooled"]
    diagnostic = read(DOC / "evaluation-categories.json")["queries"]
    if counts["lookup-8"] or counts["lookup-320"] != diagnostic["lookup-320/pooled"]:
        raise ValueError("category counts differ from the input audit")
    return report["rows"], dict(sha256=digest(path), fingerprint=report["fingerprint"])


def interval(delta):
    """The last axis is paired draw number, the first is task."""
    if delta.shape != (3, 8) or not np.isfinite(delta).all():
        raise ValueError("expected three tasks with eight paired draws")
    rng = np.random.default_rng(36738)
    draws = np.stack([r[rng.integers(8, size=(10000, 8))].mean(1) for r in delta])
    return dict(
        gain=float(delta.mean()), paired_95=np.quantile(draws.mean(0), [0.025, 0.975]).tolist()
    )


def summarize(rows, family):
    draws = [r for r in rows if r["family"] == family]
    columns = {}
    for key in draws[0]["scores"]:
        values = np.asarray(
            [[r["scores"][key] for r in draws if r["task"] == task] for task in panel.TASKS]
        )
        if values.shape != (3, 8):
            raise ValueError("incomplete paired draws")
        columns[key] = values
    return columns


def combine(matrices):
    result = {}
    for family in ("lookup-8", "lookup-320"):
        values = {k: np.stack([m[family][k] for m in matrices]) for k in matrices[0][family]}
        result[family] = dict(
            means={key: float(v.mean()) for key, v in values.items()},
            per_run={key: v.mean((1, 2)).tolist() for key, v in values.items()},
            by_task={
                key: dict(zip(panel.TASKS, v.mean((0, 2)).tolist(), strict=True))
                for key, v in values.items()
            },
        )
        if family == "lookup-320":
            result[family]["full_minus_capped"] = {
                role: interval((values[f"{role}_all"] - values[f"{role}_32"]).mean(0))
                for role in ("original", "relevant")
            }
    return result


def compare(root):
    reports, values = {}, {}
    anchor = None
    ids = None
    for name in LABELS:
        label = "b" if name == "b" else "a"
        control = read(root / f"paper-v2-10000-{label}-panel.json")
        rows, reports[name] = audit(root, name, control)
        identities = [r["identity"] for r in rows]
        if ids is None:
            ids = identities
            anchor = control["panel_sha256"]
        if identities != ids or control["panel_sha256"] != anchor:
            raise ValueError("different panel ordering")
        values[name] = {family: summarize(rows, family) for family in ("lookup-8", "lookup-320")}
    if len({r["fingerprint"] for r in reports.values()}) != 3:
        raise ValueError("repeated checkpoint")
    return dict(
        diagnostic_only=True,
        split="independent synthetic",
        seeds=list(SEEDS.values()),
        panel_sha256=anchor,
        reports=reports,
        scratch=combine([values[letter] for letter in SEEDS]),
        released_through_r0=combine([values["released"]]),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    save(args.out, compare(args.root))
