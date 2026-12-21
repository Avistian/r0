"""Exercise the full local review path with one fixed trained control. No model selection."""

import argparse
import json
import math
import time
from pathlib import Path

import torch
from architecture35 import audit, confirm, continuation, evaluate, train, watch
from graph_supply import dev_panel, dev_worker, on_track, review_rules

from r0.modules import model

ARM, SEED = "tabicl", 36701
SCOPES = ("A", "B", "C")


def ready(root, folder):
    """The first control must have its original paired start and both final health checks."""
    watch.preflight()
    recipe = train.Recipe(ARM, SEED, "medium", continuation.STEPS, "muon", extend=True)
    net = evaluate.load(recipe, folder, recipe.steps)
    fingerprint = model.weight_fingerprint(net)
    reservation, _, events = audit.receipt(folder)
    (remote,) = (e for e in events if e["stage"] == "confirmation")
    cpu = watch.read(root / "confirm" / f"medium-muon-{ARM}-{SEED}.json")
    confirm.check(remote, cpu, fingerprint, reservation["packet"]["data"], profile="medium")
    fast = watch.read(root / "validation" / "fast" / f"{ARM}-{SEED}-{watch.END}.json")
    meta = {k: fast.pop(k) for k in ("arm", "seed", "step", "fingerprint")}
    if meta != dict(arm=ARM, seed=SEED, step=watch.END, fingerprint=fingerprint):
        raise ValueError("fast review of different weights")
    rows = fast.pop("rows")
    if fast != dict(dev_panel.summarize(rows, "fast"), seconds=fast["seconds"]):
        raise ValueError("changed fast results")
    prior = [watch.read(watch.PARENT / f"fast-{s}.json")[0] for s in watch.STEPS]
    if any((r["arm"], r["seed"]) != (ARM, SEED) for r in prior):
        raise ValueError("wrong reference model")
    if review_rules.trajectory([*prior, dict(step=watch.END, fast=fast)])["stop"]:
        raise ValueError("blocked by development check")
    return net, meta


def measure(root, tables, folder, scope, out, threads):
    """Use a fresh handoff folder per measurement. Do not copy a model to the next stage."""
    torch.set_num_threads(1)
    net, meta = ready(root, folder)
    rng = torch.get_rng_state()
    out.mkdir(parents=True, exist_ok=False)
    heads = {True: net.classification, False: net.regression}
    key = on_track.fingerprint({name: heads[k].state_dict() for k, name in on_track.HEADS.items()})
    reviewer = dev_worker.LocalReviewer(tables, threads=threads)

    def log(event, **kw):
        print(event, kw["scope"], kw["seconds"], flush=True)

    tracker = on_track.Monitor(out, scope, reviewer, log)
    start = time.monotonic()
    path, sha = tracker.snapshot(watch.END, heads, key)
    scores = tracker.evaluate(path, sha, scope)
    elapsed = time.monotonic() - start
    if (
        not torch.equal(rng, torch.get_rng_state())
        or model.weight_fingerprint(net) != meta["fingerprint"]
    ):
        raise ValueError("review mutated the training state")
    watch.write(out / "receipt.json", dict(**meta, threads=threads, elapsed=elapsed, scores=scores))


def verify(rows, fingerprint):
    """Check all three caps. A single endpoint cannot certify a curriculum transition."""
    for entry, scope in zip(rows, SCOPES, strict=True):
        expected = dict(arm=ARM, seed=SEED, step=watch.END, fingerprint=fingerprint)
        if set(entry) != {*expected, "threads", "elapsed", "scores"} or any(
            entry[k] != v for k, v in expected.items()
        ):
            raise ValueError("different control for the full review")
        scores = entry["scores"]
        review_rules.validate(scores, scope)
        if (
            type(entry["threads"]) is not int
            or not 1 <= entry["threads"] <= 64
            or not scores["seconds"] <= entry["elapsed"] < math.inf
        ):
            raise ValueError("incorrect local review timing")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    trial = sub.add_parser("measure")
    for option in ("root", "tables", "folder", "out"):
        trial.add_argument("--" + option, required=True, type=Path)
    trial.add_argument("--scope", choices=SCOPES, required=True)
    trial.add_argument("--threads", type=int, default=3)
    bundle = sub.add_parser("bundle")
    bundle.add_argument("--runs", type=Path, required=True)
    bundle.add_argument("--release", type=Path, required=True)
    bundle.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.action == "measure":
        measure(args.root, args.tables, args.folder, args.scope, args.out, args.threads)
        return
    rows = [json.loads((args.runs / s / "receipt.json").read_text()) for s in SCOPES]
    watch.preflight(endpoint=args.release)
    verify(rows, watch.identities(args.release, watch.END)[ARM, SEED])
    watch.write(args.out, rows)


if __name__ == "__main__":
    main()
