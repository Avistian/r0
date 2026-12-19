"""Verify frozen weights and measure learning on unused tables or a local development panel."""

import argparse
import json
from pathlib import Path

import torch

from r0.modules import model

from .context_check import compare
from .context_predict import Average, export, restore
from .context_train import configuration, load
from .contextual import ContextualLearner
from .similarity import SimilarityLearner
from .similarity_replay import candidates, replay
from .similarity_screen import BATCH, CONFIRM, SEEDS, TEST, evaluate, inventory, summarize


def frozen_joint(pool, folder):
    checkpoint, nets = load(folder / "checkpoint.pt")
    spec = checkpoint["spec"]
    seed = spec["seed"]
    train, held = inventory(pool, seed)
    expected = configuration(
        train[: spec["tables"]],
        seed,
        ["joint"],
        spec["width"],
        spec["lr"],
        spec["queries"],
        spec["epochs"],
    )
    if spec != expected or checkpoint["step"] * BATCH != spec["epochs"] * spec["tables"]:
        raise ValueError("incomplete or unexpected training run")
    report = json.loads((folder / "screen.json").read_bytes())
    screen = report["rows"]
    if (
        report["spec"] != expected
        or report["fingerprints"] != checkpoint["fingerprints"]
        or [r["identity"] for r in screen] != [r["identity"] for r in held[:TEST]]
        or not summarize(screen, "joint")["passed"]
    ):
        raise ValueError("failed screen or mismatched checkpoint")
    path = folder / "joint.npz"
    if not path.exists():
        export(nets["joint"], path)
    joint = restore(path)
    if model.weight_fingerprint(joint) != checkpoint["fingerprints"]["joint"]:
        raise ValueError("different exported model")
    start = 2 * TEST + CONFIRM
    fresh = held[start : start + TEST]
    if len(fresh) != TEST:
        raise ValueError("insufficient held-out data")
    return spec, fresh, joint


def development_average(root, reference, tables):
    models = []
    initial = []
    sources = {}
    for prefix in ("joint-", "full-"):
        for seed in SEEDS:
            member = prefix + str(seed)
            net = restore(root / member / "joint.npz")
            if net.variant != "joint":
                raise ValueError("expected joint architecture")
            fingerprint = model.weight_fingerprint(net)
            previous = json.loads((root / member / "development.json").read_bytes())
            if previous["spec"]["seed"] != seed or previous["fingerprints"]["joint"] != fingerprint:
                raise ValueError("ensemble member changed")
            models.append(net)
            initial.append(ContextualLearner("joint", seed, net.width).eval())
            sources[member] = fingerprint
    report = replay(
        dict(
            joint=Average(models),
            initial=Average(initial),
            kernel=SimilarityLearner("kernel", SEEDS[0]),
        ),
        reference,
        tables,
    )
    report["members"] = sources
    with (root / "ensemble.json").open("x") as stream:
        json.dump(report, stream, allow_nan=False)
    print(report["paired_comparison"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pool", type=Path)
    parser.add_argument("--ensemble", action="store_true")
    parser.add_argument("--folder", type=Path, required=True)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--tables", type=Path)
    args = parser.parse_args()
    if bool(args.reference) != bool(args.tables):
        parser.error("development replay requires both the reference scores and table cache")
    torch.set_num_threads(1)
    if args.ensemble:
        if not args.reference:
            parser.error("ensemble replay requires reference and tables")
        development_average(args.folder, args.reference, args.tables)
        return 0
    if not args.pool or not args.baseline:
        parser.error("single model validation requires pool and baseline")
    spec, fresh, joint = frozen_joint(args.pool, args.folder)
    seed = spec["seed"]
    previous = candidates(args.baseline)
    nets = dict(
        joint=joint,
        initial=ContextualLearner("joint", seed, spec["width"]).eval(),
        feature=previous[f"{seed}-feature"],
        kernel=previous["kernel"],
    )
    if args.reference:
        report = replay(nets, args.reference, args.tables)
        name = "development.json"
        print(report["paired_comparison"])
    else:
        rows = evaluate(args.pool, fresh, nets, queries=1024)
        metrics = compare(rows, "joint")
        learning = summarize([dict(r, kernel=r["initial"]) for r in rows], "joint")
        print(metrics, learning, flush=True)
        passed = metrics["improves"] and learning["passed"]
        report = dict(
            summary=metrics,
            vs_initial=learning,
            rows=rows,
            status="PASS" if passed else "HOLD",
            launch_authorized=False,
        )
        name = "validation.json"
    report.update(spec=spec, fingerprints={k: model.weight_fingerprint(v) for k, v in nets.items()})
    with (args.folder / name).open("x") as stream:
        json.dump(report, stream, allow_nan=False)
    return int(report["status"] == "HOLD")


if __name__ == "__main__":
    raise SystemExit(main())
