"""One response per source, with the mechanism assigned using context-only signal."""

import argparse
import json
import time
import warnings
from pathlib import Path

import numpy as np
from breadth_draw import signal
from confirm import digest
from core_share import role
from effective import validate
from joint_validation import partition
from portfolio import ledger
from response import FAMILIES, N, native
from robust_draws import curved
from robust_report import save
from screen import observation
from sklearn.ensemble import ExtraTreesRegressor

from r0.modules.generation import TrainingMixture, mixture_numeric


def quality(x, y, i):
    if i % 3:
        return signal(x[:N], y[:N])
    train = 410
    z = mixture_numeric(x[:N], train)
    labels = y[:N].astype(float)
    errors = np.sum((labels[train:] - labels[:train].mean()) ** 2)
    if errors == 0:
        return -1.0
    model = ExtraTreesRegressor(n_estimators=16, n_jobs=1, random_state=36831)
    pred = model.fit(z[:train], labels[:train]).predict(z[train:])
    return float(1 - np.sum((labels[train:] - pred) ** 2) / errors)


def assign(scores, wide_graph, *, ordinary=1080):
    if (
        len(scores) != ordinary
        or sum(i % 3 == 0 for i in scores) != 360
        or not np.isfinite(list(scores.values())).all()
        or not 0 <= wide_graph <= 60
    ):
        raise ValueError("invalid inventory")
    ranked = sorted(scores, key=lambda i: (-scores[i], i))
    clf = [i for i in ranked if i % 3]
    reg = [i for i in ranked if not i % 3]
    graph = FAMILIES[0]
    plan = {i: (graph, "native") for i in clf[:328] + reg[:245]}
    extra = 720 - wide_graph - len(plan)
    rng = np.random.default_rng(37207)
    rest = rng.permutation(sorted(clf[328:])).tolist()
    plan.update({i: (graph, "curved") for i in rest[:extra]})
    for group in (rest[extra:], rng.permutation(sorted(reg[245:])).tolist()):
        for slot, i in enumerate(group):
            plan[i] = (FAMILIES[1 + slot % 6], "curved")
    return plan


def run(o, j):
    root = o / f"bank{j}"
    dest = o / f"route{j}"
    dest.mkdir()
    start = time.monotonic()
    supplements = []
    files = {}
    for tag in ("wide", "shape"):
        folder = o / f"{tag}{j}"
        path = folder / "probe.jsonl"
        sha = digest(path)
        if sha != json.loads((folder / "receipt.json").read_bytes())["records"]:
            raise ValueError("invalid supplement")
        files[str(path.relative_to(o))] = sha
        rows = list(ledger(path))[:60]
        if len(rows) != 60 or any("error" in r for r in rows):
            raise ValueError("missing supplement")
        supplements.extend(rows)
    first = min(partition(j)[1].values()) + 6000
    scores = {}
    for i in range(first, first + 1080):
        _, x, y = native(root, i)
        scores[i] = quality(x, y, i)
    plan = assign(scores, sum(role(r) != 2 for r in supplements))
    route_s = time.monotonic() - start
    print(j, "routed", route_s, flush=True)
    file = dest / "probe.jsonl"
    observer = TrainingMixture("reference", core="official")
    with file.open("x") as stream:
        for i in sorted(plan):
            tick = time.monotonic()
            info, x, y = native(root, i)
            family, op = plan[i]
            target = y if op == "native" else curved(x, y, i, family)
            table = observer.observe(i, x, target)
            row = observation(info, table, i, family, 0, tick)
            row.update(operation=op, signal=scores[i])
            print(json.dumps(row, allow_nan=False), file=stream)
        for row in supplements:
            print(json.dumps(row, allow_nan=False), file=stream)
    rows = list(ledger(file))
    validate(rows)
    if (
        len(rows) != 1200
        or sum(role(r) != 2 for r in rows) != 720
        or sum(r["task"] == "classification" for r in rows) != 800
    ):
        raise ValueError("unmatched routing")
    save(
        dest / "receipt.json",
        dict(
            files=files, records=digest(file), route_s=route_s, elapsed_s=time.monotonic() - start
        ),
    )
    print(j, "done", flush=True)


if __name__ == "__main__":
    warnings.filterwarnings("ignore", message="X does not have valid feature names")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("block", type=int, choices=range(48))
    args = p.parse_args()
    run(args.out, args.block)
