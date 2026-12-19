"""Compare frozen context models to the matched feature learner on fresh synthetic data."""

import argparse
import json
from pathlib import Path

import torch

from .context_tasks import diagnose
from .context_train import configuration, load
from .contextual import ARCHITECTURES
from .similarity_replay import candidates
from .similarity_screen import (
    BATCH,
    CONFIRM,
    SEEDS,
    TEST,
    TRAIN,
    evaluate,
    inventory,
    split,
    summarize,
)


def frozen(root, pool, seed):
    train, screen = split(pool, seed)
    nets = {}
    fingerprints = {}
    for folder in (root / str(seed), root / f"joint-{seed}"):
        state, models = load(folder / "checkpoint.pt")
        report = json.loads((folder / "screen.json").read_bytes())
        expected = configuration(train, seed, tuple(models), 24, 0.003, 64, 1)
        if (
            state["spec"] != expected
            or report["spec"] != expected
            or state["step"] != TRAIN // BATCH
            or report["fingerprints"] != state["fingerprints"]
            or [r["identity"] for r in report["rows"]] != [r["identity"] for r in screen]
        ):
            raise ValueError("unmatched experiment")
        for key in models:
            if key in nets or not summarize(report["rows"], key)["passed"]:
                raise ValueError("duplicate or unqualified variant")
        nets.update(models)
        fingerprints.update(state["fingerprints"])
    if tuple(nets) != ARCHITECTURES:
        raise ValueError("incomplete comparison")
    return nets, fingerprints


def compare(rows, name):
    kernel = summarize(rows, name)
    feature = summarize([dict(r, kernel=r["feature"]) for r in rows], name)
    return dict(
        kernel=kernel,
        feature=feature,
        improves=kernel["passed"] and min(feature["relative_gain"].values()) > 0,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pool", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--seed", type=int, choices=SEEDS, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    seed = args.seed
    nets, fingerprints = frozen(args.root, args.pool, seed)
    original = candidates(args.baseline)
    nets.update(feature=original[f"{seed}-feature"], kernel=original["kernel"])
    controls = diagnose(nets)
    train, held = inventory(args.pool, seed)
    fresh = held[TEST + CONFIRM : 2 * TEST + CONFIRM]
    if len(fresh) != TEST:
        raise ValueError("invalid fresh split")
    old = json.loads((args.baseline / f"{seed}.json").read_bytes())
    if old["train"] != [r["identity"] for r in train[:TRAIN]]:
        raise ValueError("unmatched feature baseline")
    rows = evaluate(args.pool, fresh, nets, queries=1024)
    metrics = {k: compare(rows, k) for k in ARCHITECTURES}
    report = dict(
        seed=seed,
        fingerprints=fingerprints,
        launch_authorized=False,
        summary=metrics,
        controls=controls,
        rows=rows,
    )
    with (args.root / str(seed) / "comparison.json").open("x") as stream:
        json.dump(report, stream, allow_nan=False)
    print(metrics, flush=True)


if __name__ == "__main__":
    main()
