"""Reproduce the two most extreme paired effects from private predictions and local truth."""

import math

import numpy as np
from mixture367 import tabicl_queries as queries

from r0.modules import comparison

from . import evaluate, frozen, rank, train

EDGES = [-float("inf"), -3, -2, -1, -0.5, -0.25, 0, 0.25, 0.5, 1, 2, 3, float("inf")]


def points(truth, classes, values):
    predictions = np.asarray(values, dtype=np.float64)
    expected = (len(truth), len(classes)) if classes else (len(truth),)
    if predictions.shape != expected or not np.isfinite(predictions).all():
        raise ValueError("unmatched query predictions")
    if classes:
        y = np.array([classes.index(t) for t in truth])
        error = np.square(np.eye(len(classes))[y] - predictions)
        return dict(
            squared=error.sum(axis=1),
            spread=float(np.abs(predictions - predictions.mean(axis=0)).sum(axis=1).mean() / 2),
            confidence=predictions.max(axis=1),
            hit=predictions.argmax(axis=1) == y,
        )
    error = predictions - np.array(truth, dtype=np.float64)
    spread = np.std(truth, dtype=np.float64)
    if spread <= 0:
        raise ValueError("constant query target")
    return dict(
        squared=error**2, residual=error / spread, spread=float(np.std(predictions) / spread)
    )


def verify(table, net_record, row):
    scored, _ = queries.dataset(table, None, saved=net_record)
    if evaluate.scores(table, scored, net_record) != row:
        raise ValueError("query replay disagrees with score record")
    e = table.episode
    p = points(e.query_targets, net_record["classes"], net_record["values"])
    error = float(p["squared"].mean())
    if not net_record["classes"]:
        error = math.sqrt(error)
    if not math.isclose(error, row["error"], rel_tol=1e-12):
        raise ValueError("independent error reduction disagrees")
    return p


def extremes(rows, values, order):
    challenger = next(name for name in order if name != rank.CONTROL)
    changes = (values[challenger] - values[rank.CONTROL]).mean(axis=0)
    return challenger, {
        int(i): dict(
            number=int(i) + 1,
            arm=challenger,
            task=rows[i]["task"],
            delta=float(changes[i]),
            per_seed=[],
        )
        for i in (changes.argmax(), changes.argmin())
    }


def check_traces(rows, values, order, traces):
    """Reconstruct the reported extremes and both errors using public squared sums."""
    arm, candidates = extremes(rows, values, order)
    if len(traces) != len(candidates):
        raise ValueError("missing trace")
    for (index, wanted), trace in zip(candidates.items(), traces, strict=True):
        row = rows[index]
        if trace != dict(wanted, per_seed=trace["per_seed"]) or [
            e["seed"] for e in trace["per_seed"]
        ] != list(frozen.SCHEDULES):
            raise ValueError("unmatched trace or seed order")
        for obs in trace["per_seed"]:
            n = obs["queries"]
            counts = [obs[name] for name in ("better", "worse", "equal")]
            if (
                n != row["queries"]
                or any(type(v) is not int or v < 0 for v in counts)
                or sum(counts) != n
            ):
                raise ValueError("invalid trace query counts")
            for name, predictor in (("baseline", rank.CONTROL), ("contender", arm)):
                error = float(row[f"{predictor}_{obs['seed']}"])
                expected = error**2 if row["task"] == "regression" else error
                if not math.isclose(obs[name + "_squared_sum"] / n, expected, rel_tol=1e-12):
                    raise ValueError("trace reduction disagrees with error table")


def bins(data):
    """Give each dataset and seed equal total mass within a task type."""
    if "residual" in data:
        return np.histogram(data["residual"], bins=EDGES)[0] / len(data["squared"])
    conf = data["confidence"]
    ids = np.minimum((conf * 10).astype(int), 9)
    weights = (np.ones(len(conf)), conf, data["hit"])
    return np.stack([np.bincount(ids, weights=w, minlength=10) for w in weights]) / len(conf)


def variation_summary(numbers):
    """Keep the lower tail visible even when typical predictions track the inputs."""
    if not numbers or not all(0 <= v < math.inf for v in numbers):
        raise ValueError("invalid predictive spread")
    return {
        "datasets": len(numbers),
        "median": float(np.median(numbers)),
        "minimum": min(numbers),
        "below_0_001": sum(v < 0.001 for v in numbers),
    }


def minority(context, truth, record):
    """Distinguish a flat score from a score that rarely wins the default argmax."""
    from sklearn.metrics import average_precision_score, roc_auc_score

    classes = record["classes"]
    counts = [context.count(k) for k in classes]
    if len(classes) != 2 or not 0 < min(counts) < 0.2 * len(context) or set(truth) != set(classes):
        raise ValueError("expected an imbalanced binary context and minority examples in queries")
    index = int(np.argmin(counts))
    y = np.asarray(truth) == classes[index]
    probabilities = np.asarray(record["values"])
    calls = probabilities.argmax(axis=1) == index
    score = probabilities[:, index]
    return dict(
        prevalence=float(y.mean()),
        predicted_rate=float(calls.mean()),
        recall=float(calls[y].mean()),
        majority_recall=float((~calls[~y]).mean()),
        roc_auc=float(roc_auc_score(y, score)),
        average_precision=float(average_precision_score(y, score)),
    )


def minority_summary(rows):
    if len(rows) != 16:
        raise ValueError("missing imbalanced binary datasets")
    return dict(
        datasets=len(rows),
        **{key: float(np.mean([r[key] for r in rows])) for key in rows[0]},
        no_predictions=sum(r["predicted_rate"] == 0 for r in rows),
        no_hits=sum(r["recall"] == 0 for r in rows),
    )


def describe(reports, files, tables, values, ranking):
    """Keep row keys, labels, logits and raw query outputs in the private run folder."""
    exemplar = reports[rank.CONTROL, min(frozen.SCHEDULES)]["rows"]
    challenger, traces = extremes(exemplar, values, ranking["order"]) if ranking else (None, {})
    raw = {
        key: queries.read(files[key], report["model"], report["private_sha256"])
        for key, report in reports.items()
    }
    groups = {(a, t): [] for a in train.ARMS for t in rank.TASKS}
    variation = {(a, s, t): [] for a, s in reports for t in rank.TASKS}
    imbalanced = {key: [] for key in reports}
    for i, spec in enumerate(comparison.arena_panel(evaluate.PANEL)):
        table = comparison.arena_table(tables, spec)
        for seed in frozen.SCHEDULES:
            samples = {}
            for arm in train.ARMS:
                row = reports[arm, seed]["rows"][i]
                sample = verify(table, raw[arm, seed][i], row)
                variation[arm, seed, row["task"]].append(sample["spread"])
                if row.get("imbalanced"):
                    e = table.episode
                    stats = minority(e.context_targets, e.query_targets, raw[arm, seed][i])
                    imbalanced[arm, seed].append(stats)
                if ranking is None:
                    continue
                groups[arm, row["task"]].append(bins(sample))
                samples[arm] = sample["squared"]
            if i in traces:
                a, b = samples[rank.CONTROL], samples[challenger]
                traces[i]["per_seed"].append(
                    dict(
                        seed=seed,
                        queries=len(a),
                        baseline_squared_sum=float(a.sum()),
                        contender_squared_sum=float(b.sum()),
                        better=int((b < a).sum()),
                        worse=int((b > a).sum()),
                        equal=int((b == a).sum()),
                    )
                )
    spread = [
        dict(arm=a, seed=s, task=t, **variation_summary(numbers))
        for (a, s, t), numbers in variation.items()
    ]
    rare = [dict(arm=a, seed=s, **minority_summary(v)) for (a, s), v in imbalanced.items()]
    if ranking is None:
        return dict(spread=spread, minority=rare)
    curves = {}
    for (arm, task), data in groups.items():
        avg = np.mean(data, axis=0)
        if task == "regression":
            curves.setdefault(arm, {})[task] = avg.tolist()
        else:
            curves.setdefault(arm, {})[task] = [
                dict(mass=m, confidence=c / m, accuracy=a / m) if m else None for m, c, a in avg.T
            ]
    return dict(traces=list(traces.values()), curves=curves, spread=spread, minority=rare)
