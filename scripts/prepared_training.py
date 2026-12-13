"""Separate finite CPU preparation from explicitly user-started GPU training.

PYTHONPATH=src python scripts/prepared_training.py prepare run.json --inventory /data/segment
The train command also requires --out /data/run.
"""

import argparse
import hashlib
import json
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

from prepared_training_measurement import rolling_generation_segment

from r0.modules.delivery import (
    Manifest,
    RollingDeliverySource,
    audit_prepared_inventory,
    export_compact_inventory,
    open_compact_inventory,
    open_prepared_inventory,
    prepare_inventory,
    summarize_prepared_supply,
)
from r0.modules.model import LearnerConfig
from r0.modules.training import TrainingConfig, run_training


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command",
        choices=("prepare", "audit", "compact", "train", "rolling-prepare", "rolling-train"),
    )
    parser.add_argument("config", type=Path)
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    restore = parser.add_mutually_exclusive_group()
    restore.add_argument("--resume", type=Path)
    restore.add_argument(
        "--only-load-model", type=Path, help="Start a fresh stage from these weights"
    )
    parser.add_argument(
        "--cpu-audit-sha256", help="Digest returned by the CPU preparation function"
    )
    parser.add_argument("--replay", type=Path, help="Source replay inventory for compact export")
    parser.add_argument(
        "--compact-tensor-path",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Decode compact/rolling arrays directly; disable for the scalar episode reference",
    )
    args = parser.parse_args()
    if args.only_load_model is not None and args.command not in ("train", "rolling-train"):
        parser.error("--only-load-model requires train or rolling-train")
    if args.cpu_audit_sha256 is not None and args.command != "train":
        parser.error("CPU audit digest applies only to replay training")
    document = json.loads(args.config.read_text())
    manifest = Manifest.from_document(document["manifest"])
    training = dict(document["training"])
    training["model"] = LearnerConfig(**training["model"])
    config = TrainingConfig(**training)
    batch = document["batch_datasets"]
    if type(batch) is not int or batch < 1 or len(manifest.tasks) != config.max_steps * batch:
        raise ValueError("finite inventory must exactly cover the optimizer update schedule")
    root = Path(__file__).resolve().parents[1] / "src" / "r0"
    identity = hashlib.sha256()
    for path in sorted(root.rglob("*.py")):
        identity.update(path.relative_to(root).as_posix().encode() + b"\0")
        identity.update(path.read_bytes() + b"\0")
    learner = hashlib.sha256(json.dumps(asdict(config), sort_keys=True).encode()).hexdigest()
    options: dict[str, Any] = dict(
        source_revision=identity.hexdigest(),
        learner_identity=learner,
        storage_bytes=document["storage_bytes"],
    )
    if args.command == "prepare":
        print(json.dumps(prepare_inventory(manifest, args.inventory, **options), indent=2))
        return
    if args.command == "audit":
        if args.out is None or args.out.resolve().is_relative_to(args.inventory.resolve()):
            parser.error("audit requires --out JSON file outside the inventory")
        if args.out.exists():
            parser.error("audit output already exists; choose a fresh report path")
        report = audit_prepared_inventory(manifest, args.inventory, **options)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("x") as handle:
            handle.write(json.dumps(report, indent=2) + "\n")
        print(args.out)
        return
    if args.command == "compact":
        if args.replay is None:
            parser.error("compact requires --replay")
        print(
            json.dumps(
                export_compact_inventory(manifest, args.replay, args.inventory, **options), indent=2
            )
        )
        return
    if args.command == "rolling-prepare":
        source = RollingDeliverySource(
            manifest,
            args.inventory,
            **options,
            **document["rolling"],
            batch_datasets=batch,
        )
        try:
            source.prepare()
            source.verify_prepared()
            receipt = {
                "status": "PREPARED",
                "identity": source.identity,
                "metrics": source.metrics,
                "config_sha256": hashlib.sha256(
                    json.dumps(
                        document, sort_keys=True, separators=(",", ":"), allow_nan=False
                    ).encode()
                ).hexdigest(),
            }
            if args.out is not None:
                args.out.parent.mkdir(parents=True, exist_ok=True)
                with args.out.open("x") as handle:
                    handle.write(json.dumps(receipt, indent=2) + "\n")
            print(json.dumps(receipt, indent=2))
        finally:
            source.close()
        return
    if args.out is None:
        parser.error("training requires --out")
    if args.command == "rolling-train":
        source = RollingDeliverySource(
            manifest,
            args.inventory,
            **options,
            **document["rolling"],
            batch_datasets=batch,
            tensor_path=args.compact_tensor_path,
        )
        try:
            if source.cursor > 0 and args.resume is None:
                raise ValueError("rolling inventory has a durable cursor; --resume is required")
            source.verify_prepared()
        except BaseException:
            source.close()
            raise
    else:
        receipt = json.loads((args.inventory / "inventory.json").read_text())
        opener = (
            open_compact_inventory
            if receipt["version"] == "compact-inventory-v1"
            else open_prepared_inventory
        )
        if args.cpu_audit_sha256 is not None:
            from modal_a100_qualification.audited_replay import open_audited_replay

            if opener is open_compact_inventory:
                parser.error("CPU audit digest applies only to replay training")
            opener = open_audited_replay
            options["audit_sha256"] = args.cpu_audit_sha256
        if opener is open_compact_inventory:
            options["consumption_out"] = args.out / "supply"
            options["tensor_path"] = args.compact_tensor_path
        source = opener(
            manifest,
            args.inventory,
            **options,
            batch_datasets=batch,
            prefetch=document.get("prefetch_batches", 2),
        )
    try:
        if config.model.execution_profile == "a100-v1" and config.device == "cuda":
            import torch

            if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
                raise ValueError("A100 candidate requires CUDA with BF16 support")
            # Device properties are incompletely typed in the upstream stub.
            if torch.cuda.get_device_properties(0).total_memory < 75 * 1024**3:  # pyright: ignore[reportUnknownMemberType]
                raise ValueError("A100 candidate requires an 80GB-class GPU")
        result = run_training(
            config,
            args.out,
            source=source,
            resume=args.only_load_model or args.resume,
            only_load_model=args.only_load_model is not None,
        )
        measurement = summarize_prepared_supply(source)
        measurement["config_sha256"] = hashlib.sha256(
            json.dumps(document, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
        ).hexdigest()
        measurement["source_identity"] = source.identity
        if args.cpu_audit_sha256 is not None:
            measurement["cpu_audit_sha256"] = args.cpu_audit_sha256
        measurement["update_spans"] = list(source.measurements)
        if len(source.measurements) > 2:
            measurement["measurement_started"] = source.measurements[2]["started"]
            measurement["measurement_finished"] = source.measurements[-1]["finished"]
        measurement["episode_representation"] = (
            "compact-tensor"
            if args.compact_tensor_path
            and (args.command == "rolling-train" or options.get("tensor_path", False))
            else "scalar-reference"
        )
        if isinstance(source, RollingDeliverySource):
            measurement["rolling_metrics"] = source.metrics
            measurement["batching"] = source.batching
            measurement["delivery_order"] = list(source.delivery_order)
            if "measurement_started" in measurement:
                epoch = time.time() - time.monotonic()
                measurement["measurement_started_unix"] = epoch + measurement["measurement_started"]
                measurement["measurement_finished_unix"] = (
                    epoch + measurement["measurement_finished"]
                )
            measurement.update(
                rolling_generation_segment(
                    source.evidence_out / "events.jsonl", relative_to=args.out
                )
            )
        (args.out / "prepared-supply.json").write_text(json.dumps(measurement, indent=2) + "\n")
        print(json.dumps({"training": result, "prepared_supply": measurement}, indent=2))
        if result["status"] != "PASS":
            raise SystemExit(1)
    finally:
        source.close()


if __name__ == "__main__":
    main()
