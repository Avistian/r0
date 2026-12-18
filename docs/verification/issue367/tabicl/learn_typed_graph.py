"""Small offline training check. Hold source graphs fixed and change only feature types."""

import argparse
import json
import math
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from audit_typed_graph import stream
from context_study import read
from mixture367 import mixture_schedule as schedules
from mixture367 import (
    tabicl_batches,
    tabicl_optimization,
    tabicl_specialists,
    tabicl_train,
    training_windows,
)
from official_reference import no_network
from paper_learning import SEEDS
from replay_origins import sha
from scale_cpu import settings

from r0.modules import model
from r0.modules.episodes import CompactPredictorView, Feature

DOC = Path(__file__).parent


def example(root, row, policy):
    """The numeric condition restores the graph's original integer codes."""
    if policy not in ("typed", "codes") or row["vocabulary"] != "declared":
        raise ValueError("use a declared graph vocabulary with a known policy")
    view, targets = tabicl_train.sample(root, row, 768, 256)
    if policy == "typed" or not view.strings:
        return view, targets
    values = view.values.copy()
    tags = view.tags.copy()
    features = list(view.features)
    for i, feature in enumerate(features):
        if feature.kind == "categorical":
            if not np.all(tags[:, i] == 3):
                raise ValueError("expected observed category")
            values[:, i] = np.asarray(view.strings)[values[:, i].astype(np.intp)].astype(
                values.dtype
            )
            tags[:, i] = 1
            features[i] = Feature(feature.name, "continuous")
    altered = CompactPredictorView(
        view.task_type,
        tuple(features),
        values,
        tags,
        (),
        view.row_ids,
        view.context_count,
        view.context_targets,
        view.classes,
        view.class_provenance,
    )
    return altered, targets


def prepare(root, audit, control, letter):
    header, outcomes, records = stream(root)
    if (
        header != audit["header"]
        or sha((root / "selection.jsonl").read_bytes()) != audit["selection_sha256"]
        or outcomes != audit["outcomes"]
        or audit["accepted"]["tables"] != len(records)
        or audit["accepted"]["query_targets"] != len(records) * 1024
        or not audit["diagnostic_only"]
        or audit["split"] != "synthetic training"
    ):
        raise ValueError("different graph inputs or incomplete audit")
    spec = settings("10000", letter)
    for k in ("support_screen", "segment_steps", "snapshot_step"):
        del spec[k]
    size = len(records)
    spec.update(mixture=header["version"], steps=size, interval=max(1, size // 2))
    held = read(control / "schedule.json")["balanced_validation"]
    pin = read(DOC / f"mixture-plans-{letter}.json")["balanced_validation"]
    if len(held) != 96 or schedules.digest(held) != pin or any(r["block"] != 94 for r in held):
        raise ValueError("changed synthetic validation set")
    exclude = {r[k] for r in held for k in ("identity", "sha256", "source_sha256")}
    rows = [r for r, _ in records]
    if size < 12 or any(
        r[k] in exclude for r in rows for k in ("identity", "sha256", "source_sha256")
    ):
        raise ValueError("insufficient or overlapping examples")
    np.random.default_rng([36743, spec["seed"]]).shuffle(rows)
    train = training_windows.expand(rows, spec["seed"])
    if (
        len(train) != size * spec["batch"]
        or len({(r["source_sha256"], r["window"]) for r in train}) != len(train)
        or not {"binary", "multiclass", "regression"} == {r["task_type"] for r in train}
    ):
        raise ValueError("unexpected task or window coverage")
    return spec, train, held


def run(root, audit_file, control, pool, letter, policy, out):
    torch.set_num_threads(1)
    audit = read(audit_file)
    spec, train, held = prepare(root, audit, control, letter)
    net = tabicl_train.build(spec, "cpu")
    optimizer = tabicl_optimization.build(net, spec)
    assert sum(p.numel() for p in net.parameters()) == 333921
    counts, totals, seen = Counter(), Counter(), Counter()
    initial = model.weight_fingerprint(net)
    history = []
    out.mkdir(exist_ok=False)
    start = time.monotonic()

    def training_input(row):
        seen[row["task_type"]] += 1
        return example(root, row, policy)

    def evaluate(step):
        print(f"stage=validation step={step} panel=balanced-v1", flush=True)
        result = tabicl_train.balanced_scores(
            net, held, lambda r: tabicl_train.sample(pool, r, 768, 256)
        )
        event = dict(
            step=step,
            counts=dict(seen),
            losses={k: totals[k] / counts[k] for k in counts},
            weights=model.weight_fingerprint(net),
            balanced=result,
        )
        print(f"step={step} macro={result['macro']:.6f}", flush=True)
        history.append(event)
        totals.clear()
        counts.clear()

    print(f"policy={policy} seed={spec['seed']} parameters=333921 initial={initial}", flush=True)
    evaluate(0)
    for step in range(1, spec["steps"] + 1):
        net.train()
        optimizer.prepare(step)
        optimizer.zero_grad(set_to_none=True)
        for key, _, report in tabicl_batches.accumulate(
            net, train, step, training_input, spec, "cpu"
        ):
            if not math.isfinite(report):
                raise ValueError("nonfinite training loss")
            totals[key] += report
            counts[key] += 1
        norm = tabicl_specialists.clip(net, spec["gradient_clip"])
        optimizer.step()
        if step == 1 or step % 16 == 0:
            losses = " ".join(f"{k}={totals[k] / n:.5f}" for k, n in counts.items())
            print(
                f"stage=training step={step}/{spec['steps']} {losses} grad_norm={float(norm):.4f} "
                f"elapsed={time.monotonic() - start:.1f}",
                flush=True,
            )
        if step in (spec["interval"], spec["steps"]):
            evaluate(step)
    if (
        seen != Counter(r["task_type"] for r in train)
        or len({event["weights"] for event in history}) != 3
    ):
        raise ValueError("incorrect task counts or unchanged parameters")
    tabicl_specialists.export(out, spec, net)
    report = dict(
        diagnostic_only=True,
        split="synthetic validation",
        policy=policy,
        training=audit["selection_sha256"],
        validation=schedules.digest(held),
        order=schedules.digest(train),
        spec=spec,
        history=history,
    )
    with (out / "result.json").open("x") as f:
        json.dump(report, f, allow_nan=False)


if __name__ == "__main__":
    sys.addaudithook(no_network)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--audit-file", type=Path, required=True)
    parser.add_argument("--control", type=Path, required=True)
    parser.add_argument("--pool", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--letter", choices=SEEDS, required=True)
    parser.add_argument("--policy", choices=("codes", "typed"), required=True)
    run(**vars(parser.parse_args()))
