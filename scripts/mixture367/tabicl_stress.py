"""Paired transfer checks on new noisy tables with two nested context sizes and null controls."""

import argparse
import hashlib
import json
import math
from dataclasses import asdict, replace
from pathlib import Path
from statistics import fmean
from typing import Any

import numpy as np
import numpy.typing as npt
import torch

from r0.modules import comparison
from r0.modules.comparison import Baseline
from r0.modules.episodes import Feature, PredictorView, Row, Target, TaskType
from r0.modules.model import Prediction, TabICLv2

from . import mixture_validation as metrics
from .mixture_schedule import digest
from .tabicl_panel import TASKS, relative_skill
from .tabicl_transfer import load_run

VERSION = "r0-367-noisy-v1"
SIGNAL = ("tree", "dense", "rare", "clusters", "tails", "masked")
FAMILIES = (*SIGNAL, "null")
WIDTHS = (12, 24, 48, 96) * 2
SHORT, LONG, QUERIES = 192, 768, 128


type Key = tuple[TaskType, str, int]
type Record = dict[str, Any]
type Targets = tuple[Target, ...]


def schedule() -> list[Key]:
    return [(t, f, i) for t in TASKS for f in FAMILIES for i in range(len(WIDTHS))]


def example(
    task: TaskType, family: str, draw: int, *, blocks: int = 1
) -> tuple[PredictorView, PredictorView, Targets]:
    """Query samples have a separate stream and never affect features or context cut points."""
    if type(draw) is not int or not 0 <= draw < len(WIDTHS):
        raise ValueError("outside noisy panel")
    if type(blocks) is not int or blocks not in (1, 2, 4):
        raise ValueError("expected one, two or four support blocks")
    width = WIDTHS[draw]
    streams = np.random.SeedSequence([36709, TASKS.index(task), FAMILIES.index(family), draw])
    params, context, query = map(np.random.default_rng, streams.spawn(3))
    order = params.permutation(width)
    # Mix observed nominal and continuous noise in every regime.
    cardinalities = {width - i: levels for i, levels in enumerate((2, 5, 13), 1)}
    if family in ("tree", "rare", "masked"):
        cardinalities[0] = 192 if family == "rare" else 6
    tokens = {
        k: np.array([f"v{j}" for j in params.permutation(n)]) for k, n in cardinalities.items()
    }
    features = tuple(
        Feature(str(i), "categorical" if k in tokens else "continuous") for i, k in enumerate(order)
    )
    direction = float(params.choice([-1, 1]))
    centers = params.normal(0, 1, (24, 6))
    class_effect = params.normal(0, 1, len(centers))
    level_effect = params.normal(0, 1, 192)
    coeff = params.standard_normal(6)
    coeff /= np.linalg.norm(coeff)
    tree = params.normal(0, 1, 8)
    skew = params.uniform(0.06, 0.16) if draw >= 4 else 0.5
    noise = params.uniform(0.12, 0.4)

    def sample(
        rng: np.random.Generator, n: int, prefix: str
    ) -> tuple[tuple[Row, ...], npt.NDArray[np.float64]]:
        x = rng.standard_normal((n, width))
        kind = rng.integers(len(centers), size=n)
        if family == "clusters":
            x[:, :6] = centers[kind] + 0.35 * x[:, :6]
        if family == "dense":
            x[:, 6:9] = x[:, :3] + 0.3 * x[:, 6:9]
        if family == "tails":
            x[:, :3] = np.exp(1.3 * x[:, :3])
        cells = x.astype(object)
        code: dict[int, npt.NDArray[np.int64]] = {}
        for j, m in cardinalities.items():
            weights = np.arange(1, m + 1, dtype=float) ** -0.85
            code[j] = rng.choice(m, n, p=weights / weights.sum())
            cells[:, j] = tokens[j][code[j]]
        if family == "tree":
            left = np.isin(code[0], [1, 2, 4])
            split = np.where(left, x[:, 1] < -0.2, x[:, 2] > 0.1)
            final = np.where(split, x[:, 3] < 0.3, x[:, 4] > 0.2)
            signal = tree[left * 4 + split * 2 + final]
        elif family == "dense":
            signal = x[:, :6] @ coeff + 0.4 * np.tanh(x[:, 4] * x[:, 5])
        elif family == "rare":
            signal = level_effect[code[0]] + 0.6 * x[:, 1] - 0.4 * np.abs(x[:, 2])
        elif family == "clusters":
            signal = class_effect[kind] + 0.25 * x[:, 6]
        elif family == "tails":
            z = x[:, 0] + 0.6 * x[:, 1] + x[:, 2]
            signal = np.log(z) + 0.35 * x[:, 3] * np.sqrt(z)
        elif family == "masked":
            # The observed missing cell carries predictive information only in one group.
            selected = rng.random(n) < 0.35
            cells[selected, 1] = None
            signal = np.where(code[0] < 2, 2 * selected - 0.7, x[:, 2]) + 0.4 * x[:, 3]
            cells[rng.random(n) < 0.15, 0] = None
            cells[rng.random(n) < 0.1, 2] = None
        else:
            signal = np.zeros(n)
        y = direction * signal + noise * rng.standard_normal(n)
        rows = tuple(Row(f"{prefix}{i}", tuple(v)) for i, v in enumerate(cells[:, order].tolist()))
        return rows, y

    support, yc = sample(context, LONG, "c")
    future, yq = sample(query, QUERIES, "q")
    # Preserve the three original streams and their exact draw sizes. In particular,
    # a larger vectorized feature draw would change the original noise and labels.
    for i, child in enumerate(streams.spawn(blocks - 1), 1):
        extra, values = sample(np.random.default_rng(child), LONG, f"extra-{i}-")
        support += extra
        yc = np.concatenate((yc, values))
    if task == "regression":
        classes = ()
        labels, targets = tuple(yc.tolist()), tuple(yq.tolist())
    else:
        n = 2 if task == "binary" else 3 + draw % 4
        classes = tuple(map(str, range(n)))
        mapping = params.permutation(n)
        mass = np.full(n, 1 / n)
        if task == "binary" or draw >= 4:
            mass[0] = skew
            mass[1:] = (1 - skew) / (n - 1)
        cuts = np.quantile(yc[:SHORT], np.cumsum(mass)[:-1])
        labels = tuple(map(str, mapping[np.searchsorted(cuts, yc)]))
        targets = tuple(map(str, mapping[np.searchsorted(cuts, yq)]))
        if set(labels[:SHORT]) != set(classes):
            raise ValueError("unidentifiable labels")
    long = PredictorView(
        task, features, support, labels, future, classes, "synthetic context" if classes else None
    )
    return replace(long, context=support[:SHORT], context_targets=labels[:SHORT]), long, targets


def tree_error(view: PredictorView, targets: Targets, scale: float) -> float:
    learner = Baseline("boosted_tree")
    learner.fit(
        dict(
            task=view.task_type,
            features=[asdict(f) for f in view.features],
            classes=list(view.classes),
            row_ids=[r.id for r in view.context],
            values=[r.values for r in view.context],
            targets=list(view.context_targets),
        )
    )
    ids, values = learner.predict(
        dict(row_ids=list(view.query_ids), values=[r.values for r in view.queries])
    )
    scores = comparison.score(
        view.task_type, list(view.classes), list(view.query_ids), list(targets), ids, values
    )
    return scores["brier"] if view.classes else scores["rmse"] / scale


def constant(view: PredictorView, targets: Targets, scale: float) -> float:
    if view.classes:
        return metrics.constant_error(view, targets, None)
    center = fmean(map(float, view.context_targets))
    return math.sqrt(fmean(((float(v) - center) / scale) ** 2 for v in targets))


@torch.inference_mode()
def measure(net: TabICLv2 | None, key: Key) -> Record:
    short, long, truth = example(*key)
    # One denominator on the two context lengths, independently computed for every learner.
    scale = (
        1.0 if long.classes else float(np.std(np.asarray(long.context_targets, dtype=np.float64)))
    )
    identity = hashlib.sha256(
        json.dumps([asdict(long), truth], sort_keys=True, allow_nan=False).encode()
    ).hexdigest()
    scores: dict[str, float] = {}
    for name, view in (("short", short), ("long", long)):
        if net is None:
            scores[name] = tree_error(view, truth, scale)
        else:
            pred: Prediction = net(view)
            if pred.query_ids != view.query_ids or pred.classes != view.classes:
                raise ValueError("changed query order or classes")
            factor = 1.0 if view.classes else pred.target_scale / scale
            scores[name] = metrics.metric(pred, truth) * factor
        scores[name + "_constant"] = constant(view, truth, scale)
    return dict(task=key[0], family=key[1], draw=key[2], identity=identity, **scores)


def summarize(rows: list[Record]) -> Record:
    if [(r["task"], r["family"], r["draw"]) for r in rows] != schedule() or len(
        {r["identity"] for r in rows}
    ) != len(rows):
        raise ValueError("expected all distinct noisy evaluation examples in order")
    scores: Record = {}
    for name in ("short", "long"):
        groups: dict[str, float] = {}
        for family in FAMILIES:
            values = [
                relative_skill(r[name], r[name + "_constant"])
                for r in rows
                if r["family"] == family
            ]
            groups[family] = fmean(values)
        signal = [r for r in rows if r["family"] in SIGNAL]
        by_task = {
            task: fmean(
                relative_skill(r[name], r[name + "_constant"]) for r in signal if r["task"] == task
            )
            for task in TASKS
        }
        scores[name] = dict(
            macro=fmean(by_task.values()),
            task=by_task,
            family={f: groups[f] for f in SIGNAL},
            null=groups["null"],
        )
    return scores


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--run", type=Path)
    source.add_argument("--tree", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("use a new output file")
    torch.set_num_threads(1)
    if args.tree:
        net, token = None, "boosted_tree"
    else:
        net, _, meta = load_run(args.run)
        token = meta["fingerprint"]
    rows: list[Record] = []
    for key in schedule():
        rows.append(measure(net, key))
        if len(rows) % len(WIDTHS) == 0:
            print(f"task={key[0]} family={key[1]} tables={len(rows)}/{len(schedule())}", flush=True)
    result = dict(
        diagnostic_only=True,
        version=VERSION,
        fingerprint=token,
        panel_sha256=digest([r["identity"] for r in rows]),
        rows=rows,
        scores=summarize(rows),
    )
    with args.out.open("x") as stream:
        json.dump(result, stream, allow_nan=False)
    print(result["scores"], flush=True)


if __name__ == "__main__":
    main()
