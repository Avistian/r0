"""Identify binary tasks where a single feature split carries most of the predictive signal."""

import argparse
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from statistics import fmean

import numpy as np
from compare_reference import IDENTITY, digest
from context_study import read
from encoding_study import save
from feature_use import reduce_context
from graph_overlap import imbalanced
from graph_pool import published
from graph_profile import earlier
from mixture367 import tabicl_train, training_windows
from mixture367.evaluate_arena import PANEL
from mixture367.mixture_validation import relative_skill
from official_reference import no_network
from row_matches import DOC, control_sources
from score_graphs import description, population

from r0.modules import comparison

LEAF = 8


@dataclass
class Rule:
    kind: str
    prior: float
    column: int = 0
    left: float = 0
    right: float = 0
    cut: float = 0
    rates: dict | None = None

    def predict(self, queries):
        if self.kind == "constant":
            return np.full(len(queries), self.prior)
        q = queries[:, self.column]
        if self.kind == "missing":
            return np.where(np.isnan(q), self.left, self.right)
        if self.rates is not None:
            q = np.asarray([self.rates.get(v, np.nan) for v in q])
        return np.where(np.isnan(q), self.prior, np.where(q <= self.cut, self.left, self.right))


def fit(x, y, categorical):
    """Minimize training Brier over single splits. No scored row is accepted here."""
    if (
        x.shape != (len(y), len(categorical))
        or y.ndim != 1
        or np.isinf(x).any()
        or not np.array_equal(np.unique(y), [0, 1])
    ):
        raise ValueError("unexpected binary inputs")
    p = float(y.mean())
    best = Rule("constant", p)
    gain = 0.0
    for j, is_category in enumerate(categorical):
        z = x[:, j]
        good = ~np.isnan(z)
        n = int(good.sum())
        m = len(y) - n
        if n >= LEAF and m >= LEAF:
            low, high = y[~good].mean(), y[good].mean()
            value = m * (low - p) ** 2 + n * (high - p) ** 2
            if value > gain:
                gain, best = value, Rule("missing", p, j, low, high)
        if n < 2 * LEAF:
            continue
        z, response = z[good], y[good]
        encoding = None
        if is_category:
            levels, ids, counts = np.unique(z, return_inverse=True, return_counts=True)
            rates = np.bincount(ids, weights=response) / counts
            z = rates[ids]
            encoding = dict(zip(levels, rates, strict=True))
        order = np.argsort(z, kind="stable")
        ordered = z[order]
        sizes = np.flatnonzero(ordered[:-1] < ordered[1:]) + 1
        sizes = sizes[(sizes >= LEAF) & (sizes <= n - LEAF)]
        if not len(sizes):
            continue
        cumulative = np.cumsum(response[order])
        first = cumulative[sizes - 1]
        a = first / sizes
        b = (cumulative[-1] - first) / (n - sizes)
        # Gain relative to returning the global prior on every present row.
        # Missing inputs continue to get the prior for a value split.
        gains = sizes * (a - p) ** 2 + (n - sizes) * (b - p) ** 2
        k = int(gains.argmax())
        if gains[k] > gain and a[k] != b[k]:
            t = sizes[k]
            lo, hi = ordered[t - 1], ordered[t]
            cut = lo / 2 + hi / 2
            if not lo <= cut < hi:
                cut = lo
            gain = gains[k]
            kind = "categorical" if is_category else "numeric"
            best = Rule(kind, p, j, a[k], b[k], cut, encoding)
    return best


def matrix(view, categorical):
    if hasattr(view, "values"):
        if (view.tags == 2).any():
            raise ValueError("expected real-valued or categorical features")
        return np.where(view.tags == 0, np.nan, view.values.astype(np.float64))
    rows = (*view.context, *view.queries)
    c = view.context_count
    x = np.empty((len(rows), len(categorical)), dtype=np.float64)
    for j, nominal in enumerate(categorical):
        values = [r.values[j] for r in rows]
        if nominal:
            levels = {v: i for i, v in enumerate(values[:c]) if v is not None}
            # Query-only levels are present and share a code absent from support.
            values = [None if v is None else levels.get(v, -1) for v in values]
        x[:, j] = values
    return x


def evaluate(view, targets):
    if (
        view.task_type != "binary"
        or len(view.classes) != 2
        or set(view.context_targets) != set(view.classes)
        or not targets
        or set(targets) - set(view.classes)
    ):
        raise ValueError("expected a declared binary task")
    c = view.context_count
    categorical = [f.kind == "categorical" for f in view.features]
    x = matrix(view, categorical)
    if len(x) != c + len(targets):
        raise ValueError("unmatched query inputs")
    y = np.array([v == view.classes[1] for v in view.context_targets], dtype=float)
    rule = fit(x[:c], y, categorical)
    p = rule.predict(x[c:])
    truth = np.array([v == view.classes[1] for v in targets], dtype=float)
    constant = float(2 * np.mean((truth - rule.prior) ** 2))
    brier = float(2 * np.mean((truth - p) ** 2))
    return dict(
        kind=rule.kind,
        skill=relative_skill(brier, constant),
        perfect=brier == 0.0,
        categorical=any(categorical),
        rare=imbalanced("binary", view.context_targets),
        labels=c,
        queries=len(truth),
    )


def summarize(rows):
    if not rows:
        return dict(windows=0)
    skill = np.asarray([r["skill"] for r in rows])
    return dict(
        windows=len(rows),
        queries=sum(r["queries"] for r in rows),
        support_rows=sum(r["labels"] for r in rows),
        mean=fmean(skill),
        median=float(np.median(skill)),
        at_least_080=int((skill >= 0.80).sum()),
        perfect=sum(r["perfect"] for r in rows),
        chosen=Counter(r["kind"] for r in rows),
        strong_by_input=Counter(r["kind"] for r in rows if r["skill"] >= 0.80),
    )


def group(rows):
    return dict(
        all=summarize(rows),
        categorical=summarize([r for r in rows if r["categorical"]]),
        imbalanced=summarize([r for r in rows if r["rare"]]),
        both=summarize([r for r in rows if r["categorical"] and r["rare"]]),
    )


def result(rows, expected):
    groups = group(rows)
    for field, column in (
        ("all", "tables"),
        ("categorical", "categorical_tables"),
        ("both", "categorical_below_20pct"),
        ("imbalanced", "below_20pct"),
    ):
        if groups[field]["windows"] != expected[column]:
            raise ValueError("unmatched binary input counts")
    if groups["all"]["queries"] != expected["queries"]:
        raise ValueError("unmatched binary queries")
    return groups


def development(tables, reference):
    if reference["panel_sha256"] != digest(PANEL) or reference["frozen_primary"] is not None:
        raise ValueError("unexpected development panel")
    rows, shorter = [], []
    for spec, control in zip(comparison.arena_panel(PANEL), reference["rows"], strict=True):
        if control["task"] != "binary":
            continue
        episode = comparison.arena_table(tables, spec).episode
        view = episode.predictor_view()
        expected = dict(
            did=spec.did,
            task=view.task_type,
            source_sha256=episode.source_task_id,
            split_sha256=episode.episode_id,
        )
        if any(control[k] != expected[k] for k in IDENTITY[:4]):
            raise ValueError("different binary comparison")
        rows.append(evaluate(view, episode.query_targets))
        if view.context_count == 3072:
            shorter.append(evaluate(reduce_context(view), episode.query_targets))
    counts = read(DOC / "task-inputs-real.json")
    if counts["panel_sha256"] != reference["panel_sha256"] or not shorter:
        raise ValueError("different development inputs")
    return dict(
        split="development",
        panel_sha256=reference["panel_sha256"],
        matched_context=group(shorter),
        **result(rows, counts["tasks"]["binary"]),
    )


def held(root):
    tasks = population(root)
    rows = []
    for row, req in tasks:
        if req.task != "binary":
            continue
        window = description(row, req)["window"]
        x, y = tabicl_train.sample(root / "graph-held", dict(row, window=window), 768, 256)
        rows.append(evaluate(x, y))
    groups = group(rows)
    if (len(rows), groups["categorical"]["windows"], groups["both"]["windows"]) != (64, 48, 15):
        raise ValueError("changed synthetic development inputs")
    return dict(
        split="synthetic development", receipt_sha256=digest(root / "graph-held.json"), **groups
    )


def training(root, pool, cohort):
    counts = read(root / f"task-inputs-{cohort}.json")
    if cohort in ("a", "b"):
        key, _, records = control_sources(root, cohort)
        field = "schedule_sha256"
    elif cohort == "pilot":
        pool = root / "graph-extended-1"
        items, key = earlier(pool)
        records = [r for r, _ in items]
        field = "selection_sha256"
    else:
        pool = root / "typed-10000"
        data, records = published(pool)
        field = "index_sha256"
        key = data[field]
    if counts[field] != key or counts["split"] != "synthetic training":
        raise ValueError("different source")
    rows = []
    for record in records:
        if record["task_type"] == "regression" or (
            cohort in ("pilot", "fresh") and record["task_type"] != "binary"
        ):
            continue
        x, y = tabicl_train.sample(pool, record, 3072, 1024)
        if x.task_type != "binary":
            continue
        for inputs, truth in training_windows.views(x, y, range(4)):
            rows.append(evaluate(inputs, truth))
        if len(rows) % 512 == 0:
            print(f"cohort={cohort} windows={len(rows)}", flush=True)
    return dict(
        split="synthetic training", **{field: key}, **result(rows, counts["tasks"]["binary"])
    )


if __name__ == "__main__":
    sys.addaudithook(no_network)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--tables", type=Path)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--pool", type=Path)
    parser.add_argument(
        "--cohort", choices=("a", "b", "pilot", "fresh", "real", "held"), required=True
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.cohort == "real":
        report = development(args.tables, read(args.reference))
    elif args.cohort == "held":
        report = held(args.root)
    else:
        report = training(args.root, args.pool, args.cohort)
    save(args.out, dict(diagnostic_only=True, cohort=args.cohort, **report))
