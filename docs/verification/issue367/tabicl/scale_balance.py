"""Audit the cost of matching selected examples, without reusing the matching objective code."""

import argparse
import csv
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import scale_candidates
import scale_stock
from official_reference import no_network
from scipy.optimize import linear_sum_assignment

FIELDS = ("log_width", "categorical", "probe", "minority", "missing")
WEIGHTS = np.array([1, 4, 5, 8, 8], dtype=float)


def features(obs):
    width = obs["features"]["width"]
    if not 1 <= width <= 256 or not 0 <= obs["categorical"] <= width:
        raise ValueError("invalid width or categorical count")
    quality = obs["quality"]["reduction"]
    score = -0.5 if quality is None else float(np.clip(quality, -0.5, 1))
    minority = obs["minority"] or 0
    return [
        math.log2(width),
        obs["categorical"] / width,
        score,
        minority / 3072,
        obs["features"]["missing"],
    ]


def verify(x, y):
    """Compare the realized distance with the minimum and the exact random-pairing mean."""
    if x.shape != y.shape or x.ndim != 2 or x.shape[1] != len(FIELDS) or not len(x):
        raise ValueError("unmatched groups")
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("nonfinite matching data")
    actual = np.abs(x - y) * WEIGHTS
    total = np.zeros((len(x), len(x)))
    expected = []
    for a, b, weight in zip(x.T, y.T, WEIGHTS, strict=True):
        distance = np.abs(a[:, None] - b[None, :]) * weight
        expected.append(float(distance.mean()))
        total += distance
    i, j = linear_sum_assignment(total)
    if not math.isclose(actual.sum(), total[i, j].sum(), rel_tol=1e-10, abs_tol=1e-8):
        raise ValueError("suboptimal placement within a cell")
    return actual, np.array(expected)


def identify(index, observation):
    if (
        index["active"] != observation["features"]["width"]
        or index["task_type"] != observation["effective"]
        or index["classes"] != observation["classes"]
        or any(index[k] != observation[k] for k in ("identity", "source_sha256", "sha256"))
    ):
        raise ValueError("measurements do not match index")
    origin = index["origin"]
    name = "graph" if origin in ("fresh", "supplement", "rare") else origin
    k = index["classes"]
    rare = None if name != "graph" or k != 2 else observation["minority"] <= 612
    return name, index["task_type"], k, rare


def cells(original, updated, before, after):
    groups = defaultdict(list)
    for left, right, prev, new in zip(original, updated, before, after, strict=True):
        group = identify(left, prev)
        if identify(right, new) != group or left["slot"] != right["slot"]:
            raise ValueError("changed placement cell")
        groups[group].append((features(prev), features(new)))
    if len(groups) != 51 or len(original) != 10000:
        raise ValueError("incomplete population")
    return groups


def summarize(groups):
    by_family = defaultdict(list)
    for (name, task, _, _), pairs in groups.items():
        x, y = (np.array(r) for r in zip(*pairs, strict=True))
        actual, random_mean = verify(x, y)
        data = np.column_stack((x, y, actual, np.broadcast_to(random_mean, x.shape)))
        for key in [(name, task), ("all", "all")]:
            by_family[key].append(data)
    for (name, task), rows in sorted(by_family.items()):
        joined = np.vstack(rows)
        x, y, actual, expected = np.split(joined, 4, axis=1)
        matched = actual.sum(axis=1)
        row = dict(
            family=name,
            task=task,
            slots=len(joined),
            cost=matched.mean(),
            median=np.median(matched),
            p90=np.quantile(matched, 0.9),
            random_cost=expected.sum(axis=1).mean(),
        )
        for field, a, b, d, e in zip(FIELDS, x.T, y.T, actual.T, expected.T, strict=True):
            row["old_coordinate_" + field] = a.mean()
            row["new_coordinate_" + field] = b.mean()
            row["cost_" + field] = d.mean()
            row["random_" + field] = e.mean()
        yield row


def audit(root, selection, digest, out):
    decision = scale_stock.read(selection / "decision.json", digest)
    if not decision["diagnostic_only"] or decision["original"] != scale_stock.SELECTED:
        raise ValueError("different experiment")
    path = root / "repeat/selected/search-repeat/index.json"
    original = scale_stock.read(path, scale_stock.SELECTED)
    current = scale_stock.read(selection / "index.json", decision["index"])
    records = scale_stock.read(selection / "observations.json", decision["observations"])
    before = [r.obs for r in scale_candidates.legacy(root).first]
    after = [r["obs"] for r in records]
    for k in ("source_sha256", "sha256", "identity", "selection_sha256"):
        if len({r[k] for r in [*before, *after]}) != 20000:
            raise ValueError("repeated source, payload or selection key")
    summaries = list(summarize(cells(original, current, before, after)))
    with out.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=summaries[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(summaries)
    print("verified", scale_stock.sha(out.read_bytes()))


if __name__ == "__main__":
    sys.addaudithook(no_network)
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "selection", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--digest", required=True, help="published decision SHA256")
    audit(**vars(parser.parse_args()))
