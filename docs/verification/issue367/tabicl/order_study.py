"""One prediction per representation of a synthetic table, without pooling predictions."""

import argparse
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean

import numpy as np
import torch
from check_symmetry import columns, recode
from context_study import read
from encoding_study import save
from mixture367 import blend_schedule, modal_reference, tabicl_specialists, tabicl_train
from mixture367.mixture_schedule import digest
from mixture367.mixture_validation import constant_error, metric, relative_skill
from official_reference import no_network

from r0.modules import model

DOC = Path(__file__).parent
TASKS = ("binary", "multiclass", "regression")


def disagreement(before, after, labels, order):
    """Align the same class probabilities before comparing argmaxes."""
    if before.shape != after.shape or before.ndim != 2 or not len(before):
        raise ValueError("different classification queries")
    count = before.shape[1]
    if sorted(order) != list(range(count)):
        raise ValueError("expected a permutation of all classes")
    if len(labels) != len(before) or not all(0 <= i < count for i in labels):
        raise ValueError("invalid query labels")
    aligned = after[:, order]
    a, b = before.argmax(1), aligned.argmax(1)
    y = torch.tensor(labels, device=a.device)
    flip = a != b
    return dict(
        mean_tv=float((before - aligned).abs().sum(1).mean() * 0.5),
        flipped=int(flip.sum()),
        lost=int((flip & (a == y)).sum()),
        gained=int((flip & (b == y)).sum()),
        both_wrong=int((flip & (a != y) & (b != y)).sum()),
    )


def measure(net, view, targets, slot):
    rng = np.random.default_rng([36747, slot])
    x = columns(view, rng)
    coded, y, order = recode(view, targets, rng)
    first = net(view)
    if first.query_ids != view.query_ids or first.classes != view.classes:
        raise ValueError("changed original output order")
    constant = constant_error(view, targets, first)
    skill = relative_skill(metric(first, targets), constant)
    out = dict(original=skill, queries=len(targets))
    out["moved"] = x.features != view.features
    for mode, u, v in (("columns", x, targets), ("targets", coded, y)):
        new = net(u)
        if (
            new.query_ids != first.query_ids
            or new.classes != first.classes
            or not math.isclose(constant_error(u, v, new), constant, rel_tol=1e-6, abs_tol=1e-8)
        ):
            raise ValueError("unmatched query order, vocabulary or baseline")
        d = dict(skill=relative_skill(metric(new, v), constant))
        if view.classes:
            labels = [view.classes.index(label) for label in targets]
            p = list(range(len(view.classes))) if mode == "columns" else order
            if [view.classes[p[k]] for k in labels] != list(v):
                raise ValueError("incorrect class permutation")
            d.update(disagreement(first.values, new.values, labels, p))
        else:
            aligned = new.values if mode == "columns" else -new.values
            d["mean_absolute_change"] = (
                float((first.values - aligned).abs().mean()) / first.target_scale
            )
        out[mode] = d
    return out


def describe(rows):
    if len(rows) != 32 or {r["queries"] for r in rows} != {256}:
        raise ValueError("need all 32 tables per task with 256 queries")
    n = sum(r["queries"] for r in rows)
    out = dict(tables=len(rows), queries=n, original=fmean(r["original"] for r in rows))
    for mode in ("columns", "targets"):
        group = [r[mode] for r in rows]
        result = dict(skill=fmean(q["skill"] for q in group))
        if "flipped" in group[0]:
            counts = {
                k: sum(q[k] for q in group) for k in ("flipped", "lost", "gained", "both_wrong")
            }
            if counts["flipped"] != sum(counts[k] for k in ("lost", "gained", "both_wrong")):
                raise ValueError("unaccounted class changes")
            result.update(
                **counts,
                flip_rate=counts["flipped"] / n,
                mean_tv=fmean(q["mean_tv"] for q in group),
            )
        else:
            result["mean_absolute_change"] = fmean(q["mean_absolute_change"] for q in group)
        out[mode] = result
    return out


def labels():
    """Keep the original checkpoints and include both final seeds of every fixed draw."""
    recipes = ("2500", "10000", "typed", *blend_schedule.VERSIONS)
    return (
        "released",
        *(f"paper-v2-{name}-{letter}" for name in recipes for letter in "ab"),
        *(f"paper-v2-10000-{letter}-step-2500" for letter in "ab"),
    )


def validate(label, info):
    early = label.endswith("-step-2500")
    condition = label.removeprefix("paper-").removesuffix("-step-2500")
    spec = modal_reference.spec(condition)
    if (
        info["spec"] != spec
        or info["steps"] != (2500 if early else spec["steps"])
        or info["status"] != ("SEGMENT_COMPLETE" if early else "MEASURED")
        or (early and spec["steps"] != 10000)
    ):
        raise ValueError("unexpected optimizer schedule or checkpoint")


def load_net(root, run, label):
    if label == "released":
        from check_released_panels import frozen

        net, expected = frozen(root)
        return net, expected, None
    data = read(root / f"{label}-capacity.json")
    info = data["measurement"]
    validate(label, info)
    if info != read(run / "measurement.json"):
        raise ValueError("unexpected training result")
    net = tabicl_specialists.load(run, info["spec"])
    if info["schedule_sha256"] != digest(read(run / "schedule.json")):
        raise ValueError("training schedule mismatch")
    return net, info["fingerprint"], data["cpu_balanced"]["cells"]


@torch.inference_mode()
def run_study(root, run, pool, label):
    held = read(run / "schedule.json")["balanced_validation"]
    pin = read(DOC / "mixture-plans-a.json")["balanced_validation"]
    if (
        digest(held) != pin
        or len(held) != 96
        or any(r["block"] != 94 for r in held)
        or set(Counter((r["arm"], r["effective_task"]) for r in held).values()) != {8}
    ):
        raise ValueError("different validation tasks")
    net, fingerprint, cells = load_net(root, run, label)
    if model.weight_fingerprint(net) != fingerprint:
        raise ValueError("different inference predictor")
    tasks = defaultdict(list)
    scores = defaultdict(list)
    for slot, item in enumerate(held):
        view, truth = tabicl_train.sample(pool, item, 768, 256)
        if item["effective_task"] != view.task_type:
            raise ValueError("unexpected validation task")
        result = measure(net, view, truth, slot)
        tasks[view.task_type].append(result)
        scores[item["arm"], view.task_type].append(result["original"])
        if (slot + 1) % 8 == 0:
            print(f"order={slot + 1}/96", flush=True)
    if cells and any(fmean(v) != cells[a][t] for (a, t), v in scores.items()):
        raise ValueError("changed a validation score before the transformation")
    if len(scores) != 12 or model.weight_fingerprint(net) != fingerprint:
        raise ValueError("incomplete or changed predictor")
    return dict(
        diagnostic_only=True,
        split="synthetic validation",
        label=label,
        fingerprint=fingerprint,
        validation=pin,
        permuted_tables=sum(r["moved"] for g in tasks.values() for r in g),
        scores={task: describe(tasks[task]) for task in TASKS},
    )


if __name__ == "__main__":
    sys.addaudithook(no_network)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--pool", required=True, type=Path)
    parser.add_argument("--label", choices=labels(), required=True)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    save(args.out, run_study(args.root, args.run, args.pool, args.label))
