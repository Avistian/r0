"""Score an explicit r0 checkpoint on the operator's 48 local TabArena development tables."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import torch

from r0.modules import comparison, model, training

PANEL = (
    Path(__file__).resolve().parents[2] / "docs/verification/issue366/search/robust/tabarena.csv"
)


def score_panel(tables, learner, target, arm, seed, step, *, query_records=None):
    """Emit only IDs, checkpoint labels and aggregate scores to operator logs."""

    def emit(event, **values):
        def fmt(value):
            if value is None:
                return "NA"
            return f"{value:.8g}" if isinstance(value, float) else str(value)

        fields = " ".join(f"{key}={fmt(value)}" for key, value in values.items())
        print(f"{event} arm={arm} seed={seed} step={step} {fields}", file=sys.stderr, flush=True)

    def progress(position, row):
        keys = (
            "did",
            "task",
            "status",
            "metric",
            "r0",
            "simple",
            "boosted_tree",
            "skill",
            "rank",
            "log_loss",
            "accuracy",
            "ece",
            "mae",
        )
        emit("eval_dataset", dataset=f"{position}/48", **{k: row[k] for k in keys if k in row})

    result = comparison.evaluate_arena(
        tables, PANEL, learner, target=target, progress=progress, query_records=query_records
    )
    for name, metrics in result["slices"].items():
        emit("eval_slice", slice=name, **metrics)
    emit(
        "eval_summary",
        status=result["status"],
        primary=result["primary"],
        scored=f"{result['overall']['count']}/48",
        refused=len(result["refusals"]),
        excluded=len(result["datasets"]) - result["overall"]["count"],
        **result["overall"],
    )
    return result


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tables", type=Path, required=True, help="Local <did>.parquet directory")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--checkpoint", type=Path, help="Exact step-* directory")
    source.add_argument("--run", type=Path, help="Score every retained full-run checkpoint")
    parser.add_argument(
        "--arm",
        choices=("native", "history", "nine-wide", "equal-weight"),
        default="unlabelled",
        help="Display label only. Verify against the checkpoint manifest.",
    )
    parser.add_argument("--target", default="target", help="Target column shared by all files")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--out", type=Path, help="New local JSON file")
    parser.add_argument("--queries", type=Path, help="New private local JSON file for query audit")
    args = parser.parse_args(argv)
    if args.run is not None:
        if args.out is not None or args.queries is not None:
            parser.error("--run writes score-<step>.json in the run directory")
        return score_run(args)
    if args.out is None:
        parser.error("--checkpoint requires --out")
    if args.queries is not None and (
        args.queries.exists()
        or args.queries.is_symlink()
        or args.queries.resolve() == args.out.resolve()
    ):
        parser.error("--queries must be a separate new file")
    if args.out.exists():
        parser.error("--out must be a new file")
    return score_checkpoint(args)


def score_run(args):
    run = json.loads((args.run / "measurement.json").read_bytes())
    if run["status"] != "COMPLETED" or run["probe"] or run["steps"] != 2500:
        raise ValueError("expected a completed full run")
    if args.arm not in ("unlabelled", run["arm"]):
        raise ValueError("arm mismatch")
    steps = [625, 1250, 1875, 2500]
    if run.get("execution_profile") == "a100-context-v2":
        steps.insert(0, 0)
    if [item["step"] for item in run["checkpoints"]] != steps:
        raise ValueError("unexpected checkpoint series")
    status = 0
    for item in run["checkpoints"]:
        step = item["step"]
        checkpoint = args.run / "training/checkpoints" / Path(item["path"]).name
        output = args.run / f"score-{step}.json"
        if output.exists() or output.is_symlink():
            raise FileExistsError(output)
        current = argparse.Namespace(**vars(args))
        current.arm, current.checkpoint, current.out = run["arm"], checkpoint, output
        # A refused dataset should not hide later diagnostics. Preserve the failure
        # status for the operator and propagate all actual execution errors.
        status |= score_checkpoint(current, expected=(run["run_id"], step, item["manifest_sha256"]))
    return status


def score_checkpoint(args, expected=None):
    state = training.load_checkpoint(args.checkpoint)
    digest = hashlib.sha256((args.checkpoint / "manifest.json").read_bytes()).hexdigest()
    if expected is not None and (state["run_id"], state["steps"], digest) != expected:
        raise ValueError("checkpoint does not match the measured run")
    config = model.LearnerConfig(**state["config"]["model"])
    learner = model.TinyLearner(config, rng=torch.Generator().manual_seed(367))
    learner.load_state_dict(state["model"], strict=True)
    identity = dict(
        checkpoint_sha256=digest,
        weights_sha256=model.weight_fingerprint(learner),
        step=state["steps"],
        arm=args.arm,
        training_seed=state["config"]["seed"],
        tasks=state["tasks"],
        examples=state["examples"],
        training_config={
            k: state["config"][k]
            for k in (
                "seed",
                "learning_rate",
                "learning_rate_schedule",
                "clip_norm",
                "weight_decay",
                "max_steps",
            )
        },
        run_id=state["run_id"],
        device=args.device,
        model=state["config"]["model"],
    )
    if config.context_readout:
        for field in ("warmup_updates", "final_fraction"):
            identity["training_config"][field] = state["config"][field]
    del state
    learner.to(args.device).eval()
    records = [] if args.queries is not None else None
    result = score_panel(
        args.tables,
        learner,
        args.target,
        args.arm,
        identity["training_seed"],
        identity["step"],
        query_records=records,
    )
    report = dict(**identity, **result)
    if records is not None:
        report["query_evidence"] = comparison.write_arena_queries(args.queries, report, records)
    output = json.dumps(report, allow_nan=False, sort_keys=True, indent=2)
    with args.out.open("x") as stream:
        print(output, file=stream)
    print(
        f"{result['status']} step={identity['step']} scored={result['overall']['count']}/48 "
        f"refused={len(result['refusals'])} primary={result['primary']}"
    )
    return 0 if result["status"] == "SCORED" else 1


if __name__ == "__main__":
    raise SystemExit(main())
