"""Reopen the CPU predictors, replay two validation points and pair the feature policies."""

import argparse
import sys
from collections import Counter
from pathlib import Path
from statistics import fmean

import torch
from audit_typed_graph import inspect
from context_study import read
from encoding_study import save
from learn_typed_graph import prepare
from mixture367 import mixture_schedule as schedules
from mixture367 import tabicl_specialists, tabicl_train
from official_reference import no_network
from paper_learning import SEEDS

from r0.modules import model


def replay(net, held, pool):
    return tabicl_train.balanced_scores(net, held, lambda r: tabicl_train.sample(pool, r, 768, 256))


def summarize(run, policy, training, spec, train, held, initial, pool):
    rep = read(run / "result.json")
    events = rep["history"]
    order = schedules.digest(train)
    if (
        rep["spec"] != spec
        or rep["policy"] != policy
        or rep["training"] != training
        or rep["validation"] != schedules.digest(held)
        or rep["order"] != order
        or rep["split"] != "synthetic validation"
        or rep["diagnostic_only"] is not True
        or [e["step"] for e in events] != [0, spec["interval"], spec["steps"]]
        or len({e["weights"] for e in events}) != 3
        or events[0]["weights"] != initial[0]
        or events[0]["balanced"] != initial[1]
    ):
        raise ValueError("unverified graph run or initialization")
    net = tabicl_specialists.load(run, spec)
    if (
        model.weight_fingerprint(net) != events[-1]["weights"]
        or sum(p.numel() for p in net.parameters()) != 333921
        or replay(net, held, pool) != events[-1]["balanced"]
    ):
        raise ValueError("different exported weights or validation replay")
    history = []
    for e in events:
        counts = Counter(r["task_type"] for r in train[: e["step"] * spec["batch"]])
        bal = e["balanced"]
        if (
            e["counts"] != counts
            or bal["tables"] != 96
            or fmean(bal["task"].values()) != bal["macro"]
        ):
            raise ValueError("different training counts or validation size")
        history.append(
            dict(step=e["step"], weights=e["weights"], task=bal["task"], macro=bal["macro"])
        )
    return dict(seed=spec["seed"], order=order, history=history)


def compare(pair):
    typed, codes = pair["typed"], pair["codes"]
    a, b = typed["history"], codes["history"]
    if (
        typed["seed"] != codes["seed"]
        or typed["order"] != codes["order"]
        or a[0] != b[0]
        or [r["step"] for r in a] != [r["step"] for r in b]
        or a[-1]["weights"] == b[-1]["weights"]
    ):
        raise ValueError("expected paired feature policies with distinct trained predictors")
    return dict(
        macro=a[-1]["macro"] - b[-1]["macro"],
        task={k: v - b[-1]["task"][k] for k, v in a[-1]["task"].items()},
    )


def study(root, name, pool):
    torch.set_num_threads(1)
    source = root / name
    audit = read(root / f"{name}.json")
    if inspect(source) != audit:
        raise ValueError("different training payloads")
    training = audit["selection_sha256"]
    runs = {}
    deltas = {}
    splits = set()
    for letter in SEEDS:
        control = root.parent / f"paper-v2-10000-{letter}"
        if (control / "interrupted").is_dir():
            control /= "interrupted"
        spec, train, held = prepare(source, audit, control, letter)
        splits.add(schedules.digest(held))
        net = tabicl_train.build(spec, "cpu")
        initial = model.weight_fingerprint(net), replay(net, held, pool)
        pair = {}
        for policy in ("typed", "codes"):
            path = root / f"{name}-{letter}-{policy}"
            print(f"replaying={path.name}", flush=True)
            pair[policy] = summarize(path, policy, training, spec, train, held, initial, pool)
        runs[letter] = pair
        deltas[letter] = compare(pair)
    if len(splits) != 1 or len(runs) != 2 or len({r["typed"]["order"] for r in runs.values()}) != 2:
        raise ValueError("unexpected validation or training order")
    return dict(
        diagnostic_only=True,
        split="synthetic validation",
        training=training,
        validation=splits.pop(),
        tables=audit["accepted"]["tables"],
        training_views=audit["accepted"]["query_targets"] // 256,
        replayed_steps=[0, audit["accepted"]["tables"]],
        runs=runs,
        typed_minus_codes=deltas,
    )


if __name__ == "__main__":
    sys.addaudithook(no_network)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--pool", type=Path, required=True)
    parser.add_argument("--name", default="graph-fresh")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    save(args.out, study(args.root, args.name, args.pool))
