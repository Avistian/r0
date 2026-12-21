"""Post hoc check of label dependence on queries without exact feature matches in context."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from architecture35 import audit, evaluate, frozen, monitors, stability, train

from r0.modules import model


def novel(x, context):
    values = x[0].numpy().copy()
    if not np.isfinite(values).all():
        raise ValueError("nonfinite features")
    values[values == 0] = 0
    known = {r.tobytes() for r in values[:context]}
    return torch.tensor([r.tobytes() not in known for r in values[context:]])


def summarize(rows):
    if not rows:
        raise ValueError("empty diagnostic")
    result = {"count": len(rows)}
    for k in rows[0]:
        reduce = np.median if k == "spread" else np.mean
        result[k] = float(reduce([r[k] for r in rows]))
    return result


@torch.inference_mode()
def measure(net, data, entries, record):
    results = {task: [] for task in monitors.COUNTS}
    for i, entry in enumerate(entries):
        if i % 16 == 0:
            print(record["arm"], record["seed"], i, "of", len(entries), flush=True)
        x, y, labels = frozen.unpack(data, entry)
        classes = entry[-1]
        task = stability.kind(classes)
        keep = novel(x, y.size(1))
        head = net.classification if classes else net.regression
        schedule = train.schedule(x.size(1))
        actual = head.forward_prepared_tables(x, y, schedule=schedule)[0].double()
        permuted = stability.shuffle(y, i)
        shuffled = head.forward_prepared_tables(x, permuted, schedule=schedule)[0].double()
        full = stability.measures(actual, shuffled, y, labels, classes)
        unseen = None
        if keep.any():
            unseen = stability.measures(actual[keep], shuffled[keep], y, labels[:, keep], classes)
        results[task].append((int(keep.sum()), full, unseen))
    cells = {}
    for task, rows in results.items():
        original = summarize([full for n, full, _ in rows])
        if original != record["metrics"][task]:
            raise ValueError("full CPU metrics differ")
        cells[task] = {
            "queries": sum(n for n, _, _ in rows),
            "unseen": summarize([item for _, _, item in rows if item is not None]),
            "entirely_unseen": summarize([item for n, _, item in rows if n == frozen.QUERIES]),
        }
    return cells


def evaluate_cell(job):
    root, arm, seed, release = job
    torch.set_num_threads(1)
    cache = root / "prepared"
    entries = monitors.verify(cache)
    data = frozen.read(cache / "monitor.bin", monitors.DATA, "cpu")
    path = release / "cpu-confirmation.json"
    records = json.loads(path.read_text())
    recipe = train.Recipe.qualified(arm, seed, audit.read(release / "survey.json"))
    (folder,) = [
        p.parent
        for p in (root / "cloud").glob(f"medium-muon-{arm}-{seed}-*/result.json")
        if audit.read(p).get("step") == recipe.steps and not audit.read(p)["exit_code"]
    ]
    net = evaluate.load(recipe, folder, recipe.steps)
    (record,) = [r for r in records if r["arm"] == arm and r["seed"] == seed]
    if (
        model.weight_fingerprint(net) != record["fingerprint"]
        or record["monitor"] != monitors.DATA
        or record["step"] != recipe.steps
    ):
        raise ValueError("wrong checkpoint or monitor")
    metrics = measure(net, data, entries, record)
    print(arm, seed, metrics, flush=True)
    return dict(arm=arm, seed=seed, metrics=metrics)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--release", type=Path, default=Path(__file__).resolve().parent / "medium")
    parser.add_argument("--workers", type=int, default=1, choices=range(1, 7))
    args = parser.parse_args()
    jobs = [
        (args.root, arm, seed, args.release) for arm in train.RETAINED for seed in frozen.SCHEDULES
    ]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        values = list(pool.map(evaluate_cell, jobs))
    with args.out.open("x") as stream:
        stream.write(
            json.dumps(values, sort_keys=True, allow_nan=False, separators=(",", ":")) + "\n"
        )
