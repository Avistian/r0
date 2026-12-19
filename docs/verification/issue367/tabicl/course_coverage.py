"""Reconcile per-window training exposure with physical tables and checked coverage."""

import hashlib
import json
from collections import Counter
from statistics import fmean

TASKS = {"binary": 3334, "multiclass": 3333, "regression": 3333}
DEV = {"binary": 29, "multiclass": 7, "regression": 12}
BLENDS = ("blend", "more", "pair", "search")


def read(path):
    return json.loads(path.read_bytes())


def validate(groups, total, *, balanced=False, real=False):
    if set(groups) != set(TASKS) or sum(r["tables"] for r in groups.values()) != total:
        raise ValueError("unexpected task groups")
    for task, row in groups.items():
        n = row["tables"]
        cats = row["categorical_tables"]
        if (
            any(type(v) is not int or v < 0 for v in row.values())
            or not n
            or (real and n != DEV[task])
            or (balanced and n != 4 * TASKS[task])
            or (not real and (row["queries"] != 256 * n or row["context_rows"] != 768 * n))
            or row["wide_above_64"] > n
            or not row["mixed_tables"] <= cats <= row["known_category_tables"] <= n
            or not cats <= row["categorical_features"] <= row["known_categories"] <= row["features"]
            or not row["categorical_with_missing"] <= row["with_missing"] <= n
            or row["categorical_with_missing"] > cats
            or not row["above_256_levels"] <= row["tables_above_32"] <= cats
            or row["with_unseen_level"] > cats
            or (balanced and row["known_categories"] != row["categorical_features"])
        ):
            raise ValueError("impossible task input counts")
        if task == "binary" and (
            not row["below_10pct"] <= row["below_20pct"] <= n
            or row["categorical_below_20pct"] > min(cats, row["below_20pct"])
        ):
            raise ValueError("impossible minority group")


def confirm(groups, views, physical=None):
    counts = Counter()
    for task, group in groups.items():
        counts.update(group)
        counts[task] = group["tables"]
        if physical is not None and (
            group["categorical_tables"] != 4 * physical[task]["typed"]
            or group["wide_above_64"] != 4 * physical[task]["wide"]
        ):
            raise ValueError("physical table counts disagree with windows")
    if any(counts.get(k) != v for k, v in views.items()):
        raise ValueError("inconsistent packed window summary")


def pooled(a, b):
    if (a["seed"], b["seed"]) != (36701, 36702) or a["schedule_sha256"] == b["schedule_sha256"]:
        raise ValueError("the original comparison requires distinct draws and seeds")
    groups = {t: Counter() for t in TASKS}
    for record in (a, b):
        validate(record["tasks"], 40000)
        confirm(record["tasks"], record["all"])
        for task in TASKS:
            groups[task].update(record["tasks"][task])
    validate(groups, 80000)
    return groups


def hits(historical, contexts, name):
    result = historical["coverage"][name]
    real = contexts["results"]["all"]
    data = dict(
        classification=result["primary"]["clf"],
        regression=result["primary"]["reg"],
        context=real["fractions"][name],
    )
    if (
        result["panels"] != 32
        or real["datasets"] != 48
        or not all(0 <= v <= 1 for v in data.values())
    ):
        raise ValueError("wrong coverage panel")
    return data


def replicability(result, name, profile):
    row = result["stability"][name]
    out = {}
    for task, n in TASKS.items():
        if row[task]["tables"] != n:
            raise ValueError("different third-sample size")
        out[task] = {}
        for label in ("useful", "hard"):
            item = row[task][label]
            if (
                item["selected"] != profile[task][label]
                or not 0 <= item["confirmed"] <= min(item["selected"], item["third"])
                or max(item["third"], item["selected"]) > n
            ):
                raise ValueError("inconsistent difficulty counts")
            out[task][label] = item
    return out


def reach(report, historical):
    """Match the historical observations and account for all occurrences of every anchor."""
    if (
        report["seal"] != historical["seal"]
        or report["historical_panels"] != historical["historical_panels"]
        or report["replay"] != historical["details"]
    ):
        raise ValueError("wrong historical neighborhood inputs")
    results = report["comparisons"]
    by_width = ("narrow", "small", "medium", "wide")
    by_levels = ("none", "few", "many")
    completeness = ("complete", "missing")
    for task, key in (("classification", "clf"), ("regression", "reg")):
        if set(results[task]) != set(historical["coverage"]):
            raise ValueError("different coverage populations")
        counts = None
        for name, row in results[task].items():
            primary = historical["coverage"][name]["primary"][key]
            if (
                not 0 <= row["expected"] <= row["full"] <= 1
                or not 0 <= row["primary"] <= row["full"]
                or abs(primary - row["primary"]) > 0.000001
            ):
                raise ValueError("inconsistent sample or population coverage")
            values = row["groups"]
            if set(values) != {*by_width, *by_levels, *completeness} or any(
                len(r) != 3 or any(type(n) is not int for n in r) or not 0 <= r[1] <= r[2] <= r[0]
                for r in values.values()
            ):
                raise ValueError("invalid anchor counts")
            sizes = {k: v[0] for k, v in values.items()}
            if counts is not None and counts != sizes:
                raise ValueError("inconsistent anchor counts")
            counts = sizes
            totals = [
                tuple(sum(values[k][j] for k in partition) for j in range(3))
                for partition in (by_width, by_levels, completeness)
            ]
            if len(set(totals)) != 1 or totals[0][0] <= 0:
                raise ValueError("incomplete anchor counts")
    return results


def load(directory, extra, decision, seal, files):
    def checked(folder, name):
        raw = (folder / name).read_bytes()
        files[name] = hashlib.sha256(raw).hexdigest()
        report = json.loads(raw)
        if report["diagnostic_only"] is not True:
            raise ValueError("expected development exposure")
        return report

    controls = {
        label: checked(directory, f"task-inputs-{label}.json")
        for label in ("a", "b", "fresh", "real")
    }
    source = {
        label: checked(extra, f"matched-{label}.json")
        for label in ("publication", "historical", "contexts", "stability", "gaps")
    }
    publication = source["publication"]["populations"]
    historical = source["historical"]
    contexts = source["contexts"]
    if (
        any(r["seal"] != seal for r in source.values())
        or any(r["historical_panels"] != decision["comparison"] for r in (historical, contexts))
        or set(publication) != set(BLENDS)
        or controls["real"]["panel_sha256"] != contexts["panel_sha256"]
        or controls["fresh"]["index_sha256"] != decision["original_index"]
    ):
        raise ValueError("coverage and selection evidence refer to different inputs")

    observed = {"10000": pooled(controls["a"], controls["b"])}
    for label, alias in (("fresh", "typed"), ("real", "dev")):
        report = controls[label]
        real = label == "real"
        observed[alias] = report["tasks"]
        validate(report["tasks"], 48 if real else 40000, balanced=not real, real=real)
        confirm(report["tasks"], report["all"])

    pair = [hits(historical, contexts, k) for k in ("10000-a", "10000-b")]
    coverage = {
        "10000": {label: fmean(r[label] for r in pair) for label in pair[0]},
        "typed": hits(historical, contexts, "fresh"),
    }
    stable = {}
    for name in BLENDS:
        proof = publication[name]
        inputs = proof["tasks"]
        meta = decision["populations"][name]
        if (
            proof["index_sha256"] != meta["index_sha256"]
            or proof["counts"]["rare_windows"] != inputs["binary"]["below_20pct"]
        ):
            raise ValueError("unmatched physical index or minority counts")
        profile = meta["profile"]["tasks"]
        validate(inputs, 40000, balanced=True)
        confirm(inputs, proof["views"], profile)
        coverage[name] = hits(historical, contexts, name)
        stable[name] = replicability(source["stability"], name, profile)
        observed[name] = inputs
    return dict(
        observed=observed,
        coverage=coverage,
        stable=stable,
        reach=reach(source["gaps"], historical),
        passed={k: v["both"] for k, v in historical["coverage"].items()},
    )
