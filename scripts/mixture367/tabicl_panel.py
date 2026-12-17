"""A balanced synthetic development panel independent of the four training pools."""

import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import fmean

import numpy as np
import torch

from r0.modules.episodes import Feature, PredictorView, Row

from . import mixture_validation as metrics
from .mixture_schedule import digest
from .tabicl_transfer import load_run

VERSION = "r0-367-diagnostic-v1"
TASKS = ("binary", "multiclass", "regression")
FAMILIES = (
    "linear",
    "nonlinear",
    "wide",
    "lookup-8",
    "lookup-320",
    "interaction",
    "missing",
    "unseen",
)
DRAWS = 8
CONTEXT, QUERIES = 512, 128


def schedule():
    return [(task, family, draw) for task in TASKS for family in FAMILIES for draw in range(DRAWS)]


def example(task, family, draw):
    """Build fresh tables from independent parameter, context and query streams."""
    if type(draw) is not int or not 0 <= draw < DRAWS:
        raise ValueError("outside diagnostic panel")
    streams = np.random.SeedSequence(
        [36705, TASKS.index(task), FAMILIES.index(family), draw]
    ).spawn(3)
    rng, train, test = map(np.random.default_rng, streams)
    width = 72 if family == "wide" else 8
    nominal = family in ("lookup-8", "lookup-320", "interaction", "missing", "unseen")
    levels = 320 if family == "lookup-320" else 8
    effects = rng.permutation(np.linspace(-1, 1, levels))
    order = rng.permutation(width)
    names = np.array([f"level-{k}" for k in rng.permutation(levels)])
    sign = float(rng.choice((-1, 1)))
    features = tuple(
        Feature(str(j), "categorical" if nominal and k == 0 else "continuous")
        for j, k in enumerate(order)
    )

    def sample(random, n, prefix):
        x = random.standard_normal((n, width))
        cells = x.astype(object)
        if nominal:
            # At 320 levels every category occurs at least once in context.
            # The independent query ordering cannot set a category's effect.
            level = (
                random.permutation(np.arange(n) % levels)
                if n >= levels
                else random.permutation(levels)[:n]
            )
            cells[:, 0] = names[level]
            response = effects[level]
            if family == "interaction":
                response = response * x[:, 1] + 0.25 * x[:, 2]
            if family == "missing":
                # Missingness is observable and predictive. A numeric signal remains.
                mask = random.random(n) < 0.25
                cells[mask, 0] = None
                cells[random.random(n) < 0.1, 1] = None
                response = np.where(mask, -1.5, response) + 0.4 * x[:, 2]
            if family == "unseen":
                # Every fourth query has a genuinely new token. The remaining
                # signal is numeric. No such token enters context.
                if prefix == "q":
                    cells[::4, 0] = [f"novel-{k}" for k in range(n // 4)]
                    response[::4] = 0
                response = response + x[:, 1]
        elif family == "linear":
            response = x[:, 0] - 0.75 * x[:, 1] + 0.5 * x[:, 2]
        elif family == "nonlinear":
            response = np.abs(x[:, 0]) + 0.5 * np.sin(3 * x[:, 1])
        else:
            response = x[:, 0] + 0.1 * x[:, 1]
        rows = tuple(Row(f"{prefix}{i}", tuple(v)) for i, v in enumerate(cells[:, order].tolist()))
        return rows, sign * response

    support, y = sample(train, CONTEXT, "c")
    future, z = sample(test, QUERIES, "q")
    if task == "regression":
        labels, targets = tuple(y.tolist()), tuple(z.tolist())
        classes = ()
    else:
        count = 2 if task == "binary" else 4
        cuts = np.quantile(y, np.arange(1, count) / count)
        classes = tuple(map(str, range(count)))
        labels = tuple(map(str, np.searchsorted(cuts, y)))
        targets = tuple(map(str, np.searchsorted(cuts, z)))
        if set(labels) != set(classes):
            raise ValueError("context lacks a declared class")
    return PredictorView(
        task, features, support, labels, future, classes, "diagnostic context" if classes else None
    ), targets


def relative_skill(loss: float, baseline: float) -> float:
    """Symmetric, bounded and invariant to the common units of the two losses."""
    if any(v < 0 or not math.isfinite(v) for v in (loss, baseline)):
        raise ValueError("expected finite nonnegative losses")
    scale = max(loss, baseline)
    if not scale:
        return 0.0
    a, b = loss / scale, baseline / scale
    return (b - a) / (a + b)


def summarize(rows):
    if [(r["task"], r["family"], r["draw"]) for r in rows] != schedule():
        raise ValueError("expected every diagnostic table exactly once in order")
    cells = {}
    for task in TASKS:
        cells[task] = {}
        for family in FAMILIES:
            group = [r for r in rows if r["task"] == task and r["family"] == family]
            for r in group:
                relative_skill(r["loss"], r["shuffled"])
            cells[task][family] = dict(
                loss=fmean(r["loss"] for r in group),
                constant=fmean(r["constant"] for r in group),
                shuffled=fmean(r["shuffled"] for r in group),
                skill=fmean(relative_skill(r["loss"], r["constant"]) for r in group),
                label_wins=sum(r["loss"] < r["shuffled"] for r in group),
            )
    by_task = {t: fmean(c["skill"] for c in cell.values()) for t, cell in cells.items()}
    by_family = {f: fmean(cells[t][f]["skill"] for t in TASKS) for f in FAMILIES}
    return dict(cells=cells, task=by_task, family=by_family, macro=fmean(by_task.values()))


@torch.inference_mode()
def measure(net):
    from dataclasses import asdict, replace

    rows = []
    for i, (task, family, draw) in enumerate(schedule()):
        view, targets = example(task, family, draw)
        identity = hashlib.sha256(
            json.dumps([asdict(view), targets], sort_keys=True, allow_nan=False).encode()
        ).hexdigest()
        order = np.random.default_rng([36706, i]).permutation(CONTEXT)
        changed = replace(view, context_targets=tuple(view.context_targets[k] for k in order))
        pred = net(view)
        shuffled = net(changed)
        for p in (pred, shuffled):
            if p.query_ids != view.query_ids or p.classes != view.classes:
                raise ValueError("changed query or class order")
        if (pred.target_scale, pred.target_location) != (
            shuffled.target_scale,
            shuffled.target_location,
        ):
            raise ValueError("context permutation changed target normalization")
        rows.append(
            dict(
                task=task,
                family=family,
                draw=draw,
                identity=identity,
                loss=metrics.metric(pred, targets),
                shuffled=metrics.metric(shuffled, targets),
                constant=metrics.constant_error(view, targets, pred),
            )
        )
        if (i + 1) % DRAWS == 0:
            print(
                f"stage=challenge task={task} family={family} tables={i + 1}/{len(schedule())}",
                flush=True,
            )
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    net, _, metadata = load_run(args.run)
    rows = measure(net)
    panel = digest([r["identity"] for r in rows])
    summary = summarize(rows)
    with args.out.open("x") as stream:
        print(
            json.dumps(
                dict(
                    version=VERSION,
                    panel_sha256=panel,
                    diagnostic_only=True,
                    fingerprint=metadata["fingerprint"],
                    rows=rows,
                    summary=summary,
                ),
                allow_nan=False,
            ),
            file=stream,
        )
    print(f"stage=challenge macro={summary['macro']:.6f}", flush=True)


if __name__ == "__main__":
    main()
