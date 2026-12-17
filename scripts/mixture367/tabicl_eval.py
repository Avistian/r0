"""Measure learning in one frozen TabICLv2 run, separately from training."""

import argparse
import json
from pathlib import Path

import torch

from r0.modules import model

from . import mixture_schedule, mixture_validation
from .similarity import SimilarityLearner
from .similarity_replay import replay
from .similarity_screen import inventory
from .tabicl_train import build, evaluate, sample, warm_start


def synthetic_test(nets, rows, spec, plan, read):
    ids = {r["identity"] for r in rows}
    if len(ids) != 384 or ids.intersection(plan["validation"]):
        raise ValueError("expected separate synthetic tables")
    if spec["task"] != "shared":
        rows = [
            r for r in rows if (r["task_type"] == "regression") == (spec["task"] == "regression")
        ]
    metrics = {k: evaluate(v, map(read, rows)) for k, v in nets.items()}
    print(metrics, flush=True)
    return dict(synthetic=metrics, identities=[r["identity"] for r in rows])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--initial", type=Path)
    parser.add_argument("--pool", type=Path)
    parser.add_argument("--tables", type=Path)
    parser.add_argument("--reference", type=Path)
    parser.add_argument(
        "--check-context",
        action="store_true",
        help="only check label use on mixture validation tables",
    )
    parser.add_argument(
        "--extra-validation",
        type=int,
        help="run --check-context only on this many additional validation tables",
    )
    parser.add_argument(
        "--skip-extra",
        type=int,
        default=0,
        help="skip previously used additional validation tables before scoring the next slice",
    )
    args = parser.parse_args()
    if args.skip_extra < 0 or (args.skip_extra and args.extra_validation is None):
        parser.error("--skip-extra requires --extra-validation and a nonnegative offset")
    if args.extra_validation is not None and (not args.check_context or args.extra_validation < 1):
        parser.error("--extra-validation requires --check-context and a positive count")
    if args.pool is None and not (args.tables and args.reference):
        parser.error("supply the synthetic pool or a development reference and its tables")
    if bool(args.tables) != bool(args.reference):
        parser.error("development comparison requires both reference and tables")
    torch.set_num_threads(1)
    net = model.load_tabicl(args.run / "inference.npz")
    state = torch.load(args.run / "checkpoint.pt", map_location="cpu", weights_only=True)
    plan = state["plan"]
    spec = plan["spec"]
    if args.check_context and ("mixture" not in spec or args.pool is None or args.tables):
        parser.error("--check-context requires a mixture run and only the synthetic pool")
    initial = build(spec, "cpu").eval()
    prior = warm_start(initial, args.initial) if args.initial else None
    if prior != plan.get("initial_fingerprint"):
        raise ValueError("provide the original starting weights for this stage")
    fingerprint = model.weight_fingerprint(net)
    if (
        fingerprint != state["fingerprint"]
        or state["step"] != spec["steps"]
        or net.config != initial.config
        or (args.tables and spec["task"] != "shared")
    ):
        raise ValueError("expected a final checkpoint and a shared model for real-table replay")
    del state
    nets = dict(tabicl=net, initial=initial)
    if not args.check_context:
        nets["kernel"] = SimilarityLearner("kernel", spec["seed"]).eval()
    report = dict(
        spec=spec, fingerprint=fingerprint, initial_fingerprint=prior, launch_authorized=False
    )
    if args.pool:

        def read(row):
            return sample(args.pool, row, spec["context"], spec["queries"])

        if "mixture" in spec:
            manifest = mixture_schedule.manifest(args.pool, spec)
            if (
                mixture_schedule.digest(manifest) != plan["schedule_sha256"]
                or json.loads((args.run / "schedule.json").read_bytes()) != manifest
            ):
                raise ValueError("changed training schedule")
            report["schedule_sha256"] = plan["schedule_sha256"]
            rows = manifest["validation" if args.check_context else "test"]
            if args.extra_validation is not None:
                rows = mixture_schedule.extra_validation(
                    args.pool, spec, manifest, args.extra_validation, skip=args.skip_extra
                )
                report["extra_validation_start"] = spec["validation"] + args.skip_extra
                report["extra_validation_sha256"] = mixture_schedule.digest(rows)
        else:
            _, held = inventory(args.pool, spec["seed"])
            # Keep the first 1408 tables used in earlier experiments out of this check.
            rows = held[1408:1792]
        if args.check_context:
            report["context"] = mixture_validation.check_context(net, rows, read)
            print(report["context"]["summary"], flush=True)
        else:
            report.update(synthetic_test(nets, rows, spec, plan, read))
    if args.tables:
        result = replay(nets, args.reference, args.tables)
        print(result["paired_comparison"], flush=True)
        report.update(development=result)
    with args.out.open("x") as stream:
        json.dump(report, stream, allow_nan=False)


if __name__ == "__main__":
    main()
