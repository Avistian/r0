"""Write an explicit finite qualification/training configuration; allocate nothing.

This produces candidate workloads, not a declaration that all selected families
support a shape or that a model fits the target GPU. Prepare and measure first.
"""

import argparse
import json
import tomllib
from dataclasses import asdict
from pathlib import Path

from r0.modules import delivery as d
from r0.modules import generation as g
from r0.modules import priors as p
from r0.modules.model import LearnerConfig
from r0.modules.training import TrainingConfig


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--production-profile",
        choices=("original", "bounded-activations-v1", "calibrated-graph-v1"),
        default="original",
    )
    parser.add_argument("--families", nargs="+", default=["analytic/linear"])
    parser.add_argument("--scale", choices=("pilot", "small", "medium", "target"), default="medium")
    parser.add_argument("--rows", type=int, default=1024)
    parser.add_argument("--features", type=int, default=64)
    parser.add_argument("--datasets", type=int, default=64)
    parser.add_argument("--batch-datasets", type=int, default=1)
    split = parser.add_mutually_exclusive_group()
    split.add_argument("--context-fraction", type=float, default=0.8)
    split.add_argument("--stage", choices=("A", "B", "C"), help="Use the configured stage split")
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument(
        "--learning-rate-schedule",
        choices=("constant", "linear-cooldown", "warmup-cosine"),
        default="constant",
    )
    parser.add_argument("--warmup-updates", type=int, default=0)
    parser.add_argument("--final-fraction", type=float, default=0.1)
    parser.add_argument(
        "--task", choices=("regression", "binary", "multiclass"), default="regression"
    )
    parser.add_argument("--classes", type=int, default=3)
    parser.add_argument("--seed", type=int, default=33)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--seconds", type=float, default=3600)
    parser.add_argument("--host-memory-gib", type=float, default=64)
    parser.add_argument("--storage-gib", type=float, default=20)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("--out already exists; preserve the prior run configuration")
    if not 4 <= args.rows <= 60000 or not 1 <= args.features <= 256:
        parser.error("declared envelope is 4..60000 rows and 1..256 features")
    if (
        not 1 <= args.datasets <= 4096
        or args.batch_datasets < 1
        or args.datasets % args.batch_datasets
    ):
        parser.error("use 1..4096 datasets in complete batches for each finite segment")
    if not 0 < args.context_fraction < 1 or args.storage_gib <= 0:
        parser.error("context fraction must be in (0,1); storage must be positive")
    catalog = g.production_family_components(profile=args.production_profile)
    unknown = set(args.families) - set(catalog)
    if unknown:
        parser.error(f"unknown families: {sorted(unknown)}")
    classes = 0 if args.task == "regression" else 2 if args.task == "binary" else args.classes
    task = p.LinearRecipe(
        version="linear-production-v1" if args.rows > 20000 else "linear-v1",
        task_type=args.task,
        classes=classes,
    )
    low = high = args.context_fraction
    if args.stage:
        presets = Path(__file__).resolve().parents[1] / "configs/training/stage_splits.toml"
        bounds = tomllib.loads(presets.read_text())[args.stage]
        # Uniform over valid whole counts. Fractional draws can round below the minimum.
        low = (args.rows * bounds["min_percent"] + 99) // 100
        high = (args.rows * bounds["max_percent"]) // 100 + 1
        if not 1 <= low < high <= args.rows:
            parser.error("no valid context count for this stage and row count")
    shape = p.TabICLShapeOptions(
        min_features=args.features,
        max_features=args.features,
        max_seq_len=args.rows,
        min_train_size=low,
        max_train_size=high,
        version="tabicl-9530bd6-shape-large-rows-v1"
        if args.rows > 20000
        else "tabicl-9530bd6-shape-options-v1",
    )
    specs: list[d.TaskSpec] = []
    for i in range(args.datasets):
        family = args.families[i % len(args.families)]
        entry = catalog[family]
        request = g.dataset_family_request(
            task=task,
            shape=shape,
            mechanism=entry["mechanism"],
            seed=args.seed,
            start=i,
            count=1,
            causal_limits=p.CausalLimits(**entry["causal_limits"]),
            max_bytes=int(args.storage_gib * 2**30),
        )
        specs.append(d.TaskSpec(family, request))
    model = LearnerConfig.a100(scale=args.scale)
    model = LearnerConfig(**{**asdict(model), "max_context": args.rows, "max_queries": args.rows})
    config = TrainingConfig(
        model=model,
        learning_rate=args.learning_rate,
        learning_rate_schedule=args.learning_rate_schedule,
        warmup_updates=args.warmup_updates,
        final_fraction=args.final_fraction,
        max_steps=args.datasets // args.batch_datasets,
        device=args.device,
        max_wall_seconds=args.seconds,
        max_memory_gib=args.host_memory_gib,
        tracking="disabled",
    )
    document = {
        "manifest": d.Manifest(tuple(specs)).document(),
        "training": asdict(config),
        "batch_datasets": args.batch_datasets,
        "prefetch_batches": 2,
        "storage_bytes": int(args.storage_gib * 2**30),
        "qualification": "CANDIDATE_NOT_HARDWARE_QUALIFIED",
        "production_profile": args.production_profile,
        "production_profiles": {
            family: catalog[family]["production_profile"] for family in args.families
        },
    }
    if args.stage:
        document["stage"] = args.stage
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(document, indent=2) + "\n")
    print(f"Candidate run configuration: {args.out}")


if __name__ == "__main__":
    main()
