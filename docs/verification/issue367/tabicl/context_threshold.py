"""Audit one label-only cutoff per predictor on imbalanced development datasets."""

import argparse
import csv
import hashlib
import json
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np


def partition(view, number):
    if view.task_type != "binary" or len(view.classes) != 2 or not 1 <= number <= 48:
        raise ValueError("need a binary panel view")
    rng = np.random.default_rng([36793, number])
    chosen = set()
    counts = []
    for label in view.classes:
        members = [i for i, y in enumerate(view.context_targets) if y == label]
        counts.append(len(members))
        chosen.update(int(i) for i in rng.permutation(members)[: len(members) // 4])
    if min(counts) < 4 or min(counts) * 5 >= view.context_count:
        raise ValueError("expected an imbalanced task")
    selected = sorted(chosen)
    kept = [i for i in range(view.context_count) if i not in chosen]
    test = replace(
        view,
        context=tuple(view.context[j] for j in kept),
        context_targets=tuple(view.context_targets[j] for j in kept),
    )
    held = replace(test, queries=tuple(view.context[j] for j in selected))
    targets = tuple(view.context_targets[j] for j in selected)
    if (
        set(held.query_ids) & set(test.query_ids)
        or held.context_count + len(selected) != view.context_count
    ):
        raise ValueError("calibration and test rows overlap")
    return held, test, targets, counts.index(min(counts))


def cutoff(majority):
    if (
        majority.ndim != 1
        or not majority.size
        or not np.isfinite(majority).all()
        or np.any((majority < 0) | (majority > 1))
    ):
        raise ValueError("need probabilities on majority calibration examples")
    rank = (len(majority) + 1) // 100
    return float(np.sort(majority)[-rank]) if rank else 1.0


def decisions(probabilities, index, threshold):
    if (
        index not in (0, 1)
        or not 0 <= threshold <= 1
        or probabilities.ndim != 2
        or probabilities.shape[1] != 2
        or not len(probabilities)
        or not np.isfinite(probabilities).all()
        or np.any((probabilities < 0) | (probabilities > 1))
        or not np.allclose(probabilities.sum(1), 1.0, atol=1.0e-5, rtol=0.0)
    ):
        raise ValueError("need valid binary probabilities and a fixed threshold")
    return np.argmax(probabilities, axis=1) == index, probabilities[:, index] > threshold


OFFICIAL = "573f6b63f5ef5f045dd791c2722db6980548fb437b2b6b43a05a071f8573cb2c"
LABELS = ("a", "b", "released")


def predictor(args, origin):
    import official_reference as upstream
    from mixture367.tabicl_queries import predict
    from view_replay import check_run

    from r0.modules import model

    if args.label == "released":
        if origin["model"] != upstream.metadata():
            raise ValueError("unexpected upstream environment")
        source = args.root / "official"
        paths = {"classifier": upstream.weights(source, "classifier")}
        return (
            lambda view: upstream.predict(view, paths),
            origin["model"],
            lambda: upstream.weights(source, "classifier"),
        )
    run = args.root.parent / ("paper-v2-search-repeat-" + args.label)
    while (run / "continuation").is_dir():
        run = run / "continuation"
    net = check_run(run, args.label)
    before = model.weight_fingerprint(net)

    def verify():
        if before != model.weight_fingerprint(net):
            raise ValueError("model changed")

    return lambda view: predict(net, view), dict(fingerprint=before), verify


def assess(prediction, held, test, outcomes, index, saved):
    pre = dict(
        context=[r.id for r in test.context],
        calibration=list(held.query_ids),
        queries=list(test.query_ids),
        classes=list(test.classes),
    )
    if saved is not None and any(saved[k] != v for k, v in pre.items()):
        raise ValueError("changed review rows or class mapping")
    calibration = prediction(held)["values"] if saved is None else saved["calibration_values"]
    probs = np.asarray(calibration, dtype=float)
    decisions(probs, index, 0.5)
    if len(probs) != len(outcomes):
        raise ValueError("missing calibration probabilities")
    majority = np.asarray([y != held.classes[index] for y in outcomes])
    limit = cutoff(probs[majority, index])
    values = prediction(test)["values"] if saved is None else saved["values"]
    result = np.asarray(values, dtype=float)
    if len(result) != len(test.queries):
        raise ValueError("incomplete test probabilities")
    original, changed = decisions(result, index, limit)
    return (
        dict(pre, values=values, calibration_values=calibration),
        original,
        changed,
        limit,
        int(majority.sum()),
    )


def compare(args):
    import torch
    from mixture367.evaluate_arena import PANEL
    from mixture367.tabicl_queries import read, write

    from r0.modules import comparison

    torch.set_num_threads(1)
    raw = (args.root / "official/single/reference.json").read_bytes()
    origin = json.loads(raw)
    if (
        hashlib.sha256(raw).hexdigest() != OFFICIAL
        or hashlib.sha256(PANEL.read_bytes()).hexdigest() != origin["model"]["panel_sha256"]
    ):
        raise ValueError("the panel or original reference changed")
    prediction, weights, verify = predictor(args, origin)
    metadata = dict(origin=OFFICIAL, condition=args.label, weights=weights, seed=36793, rate=0.01)
    saved = read(args.private, metadata, args.verify) if args.verify else [None] * 16
    if len(saved) != 16:
        raise ValueError("need 16 private records")
    records, public = [], []
    began = time.monotonic()
    for i, (spec, expected) in enumerate(
        zip(comparison.arena_panel(PANEL), origin["rows"], strict=True), 1
    ):
        if spec.task != "binary":
            continue
        e = comparison.arena_table(args.tables, spec).episode
        view = e.predictor_view()
        if 5 * min(view.context_targets.count(c) for c in view.classes) >= view.context_count:
            continue
        if (
            spec.did != expected["did"]
            or e.source_task_id != expected["source_sha256"]
            or e.episode_id != expected["split_sha256"]
        ):
            raise ValueError("development data changed")
        held, test, y, index = partition(view, i)
        record, default, revised, threshold, m = assess(
            prediction, held, test, y, index, saved[len(records)]
        )
        records.append(record)
        truth = np.asarray([v == view.classes[index] for v in e.query_targets])
        if not 0 < truth.sum() < len(truth):
            raise ValueError("missing binary outcomes")
        row = dict(
            number=i,
            model=args.label,
            labeled=test.context_count,
            calibration=len(y),
            majority=m,
            queries=len(truth),
            cutoff=threshold,
        )
        for k, selected in (("default", default), ("target", revised)):
            row[k + "_recall"] = float(selected[truth].mean())
            row[k + "_fpr"] = float(selected[~truth].mean())
        public.append(row)
        print(
            "checked", args.label, len(records), i, round(time.monotonic() - began, 2), flush=True
        )
    verify()
    if len(records) != 16 or sum(len(r["queries"]) for r in records) != 15922:
        raise ValueError("incomplete private results")
    digest = write(args.private, metadata, records) if args.verify is None else args.verify
    with args.out.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=public[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(public)
    print("verified", args.label, digest, hashlib.sha256(args.out.read_bytes()).hexdigest())


if __name__ == "__main__":
    from official_reference import no_network

    sys.addaudithook(no_network)
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "tables", "private", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--label", choices=LABELS, required=True)
    parser.add_argument(
        "--verify", help="Recompute using the given SHA-256 for the private records"
    )
    compare(parser.parse_args())
