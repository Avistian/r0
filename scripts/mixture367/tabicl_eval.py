"""Measure learning in one frozen shared TabICLv2 run, separately from training."""

import argparse
import json
from pathlib import Path

import torch

from r0.modules import model

from .similarity import SimilarityLearner
from .similarity_replay import replay
from .similarity_screen import inventory
from .tabicl_train import build, evaluate, sample, warm_start


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--initial", type=Path)
    parser.add_argument("--pool", type=Path)
    parser.add_argument("--tables", type=Path)
    parser.add_argument("--reference", type=Path)
    args = parser.parse_args()
    if args.pool is None and not (args.tables and args.reference):
        parser.error("supply the synthetic pool or a development reference and its tables")
    if bool(args.tables) != bool(args.reference):
        parser.error("development comparison requires both reference and tables")
    torch.set_num_threads(1)
    net = model.load_tabicl(args.run / "inference.npz")
    state = torch.load(args.run / "checkpoint.pt", map_location="cpu", weights_only=True)
    plan = state["plan"]
    spec = plan["spec"]
    initial = build(spec, "cpu").eval()
    prior = warm_start(initial, args.initial) if args.initial else None
    if prior != plan.get("initial_fingerprint"):
        raise ValueError("provide the original starting weights for this stage")
    fingerprint = model.weight_fingerprint(net)
    if (
        fingerprint != state["fingerprint"]
        or state["step"] != spec["steps"]
        or net.config != initial.config
        or spec["task"] != "shared"
    ):
        raise ValueError("expected the final shared checkpoint")
    del state
    nets = dict(
        tabicl=net, initial=initial, kernel=SimilarityLearner("kernel", spec["seed"]).eval()
    )
    report = dict(
        spec=spec, fingerprint=fingerprint, initial_fingerprint=prior, launch_authorized=False
    )
    if args.pool:
        _, held = inventory(args.pool, spec["seed"])
        # Keep the first 1408 tables used in earlier experiments out of this check.
        rows = held[1408:1792]
        ids = [r["identity"] for r in rows]
        if len(rows) != 384 or set(ids) & set(plan["validation"]):
            raise ValueError("expected untouched synthetic tables")
        data = [sample(args.pool, r, spec["context"], spec["queries"]) for r in rows]
        metrics = {k: evaluate(v, data) for k, v in nets.items()}
        print(metrics, flush=True)
        report.update(synthetic=metrics, identities=ids)
    if args.tables:
        result = replay(nets, args.reference, args.tables)
        print(result["paired_comparison"], flush=True)
        report.update(development=result)
    with args.out.open("x") as stream:
        json.dump(report, stream, allow_nan=False)


if __name__ == "__main__":
    main()
