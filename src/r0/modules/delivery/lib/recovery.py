"""Retained full-trainer recovery witness with prefetched work and archive faults."""

import shutil
from dataclasses import replace
from pathlib import Path
from typing import Any, cast

import torch

from r0.modules.delivery.lib.contracts import Manifest
from r0.modules.delivery.lib.report import read_events, write_json
from r0.modules.delivery.lib.source import DeliverySource
from r0.modules.generation import generate_requested_task, load_group, save_group
from r0.modules.training import ExecutionBudget, Trainer, TrainingConfig


def compare_training_states(expected: Any, actual: Any) -> dict[str, Any]:
    """Compare state structure/scalars exactly and tensors within recovery tolerance."""
    failures: list[str] = []
    maximum = 0.0

    def compare(left: Any, right: Any, path: str) -> None:
        nonlocal maximum
        if isinstance(left, torch.Tensor):
            if (
                not isinstance(right, torch.Tensor)
                or left.shape != right.shape
                or left.dtype != right.dtype
            ):
                failures.append(path)
                return
            a, b = left.detach().cpu(), right.detach().cpu()
            if a.numel():
                maximum = max(maximum, float((a.double() - b.double()).abs().max()))
            if not torch.allclose(a, b, rtol=1e-5, atol=1e-6):
                failures.append(path)
        elif isinstance(left, dict):
            if not isinstance(right, dict) or set(cast(dict[Any, Any], left)) != set(
                cast(dict[Any, Any], right)
            ):
                failures.append(path)
                return
            for key, value in cast(dict[Any, Any], left).items():
                compare(value, right[key], f"{path}.{key}")
        elif isinstance(left, (list, tuple)):
            if type(cast(Any, left)) is not type(right) or len(cast(list[Any], left)) != len(right):
                failures.append(path)
                return
            for i, (a, b) in enumerate(zip(cast(list[Any], left), right, strict=True)):
                compare(a, b, f"{path}[{i}]")
        elif type(left) is not type(right) or left != right:
            failures.append(path)

    compare(expected, actual, "state")
    return {"matches": not failures, "maximum_difference": maximum, "differences": failures}


def verify_delivery_recovery(
    manifest: Manifest,
    config: TrainingConfig,
    out: Path,
    *,
    batch_datasets: int = 1,
    storage_bytes: int = 5 * 2**30,
) -> dict[str, Any]:
    if (out / "recovery.json").exists():
        raise ValueError("recovery run exists")
    out.mkdir(parents=True, exist_ok=True)
    if (
        type(batch_datasets) is not int
        or batch_datasets < 1
        or len(manifest.tasks) % batch_datasets
    ):
        raise ValueError("manifest must contain complete positive dataset batches")
    updates = len(manifest.tasks) // batch_datasets
    if updates < 2:
        raise ValueError("recovery requires at least two updates for rollback")
    config = replace(config, max_steps=updates)
    budget = ExecutionBudget(
        out / "budget.json",
        max_steps=2 * config.max_steps + 1,
        max_seconds=config.max_wall_seconds,
        memory_gib=config.max_memory_gib,
    )
    if config.device == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.75)  # pyright: ignore[reportUnknownMemberType] -- torch stub
    budget.start()
    trainers: list[Trainer] = []
    try:
        baseline_source = DeliverySource(
            manifest,
            out / "baseline",
            prefetch=4,
            batch_datasets=batch_datasets,
            storage_bytes=storage_bytes,
            cache_bytes=min(2**30, storage_bytes),
        )
        baseline = Trainer(
            config, out / "baseline" / "training", source=baseline_source, budget=budget
        )
        trainers.append(baseline)
        expected = [baseline.step().task_ids for _ in range(updates)]
        baseline.checkpoint()
        baseline.finish()
        source = DeliverySource(
            manifest,
            out / "restart",
            prefetch=4,
            mode="cache",
            batch_datasets=batch_datasets,
            storage_bytes=storage_bytes,
            cache_bytes=min(2**30, storage_bytes),
        )
        interrupted = Trainer(config, out / "restart" / "training", source=source, budget=budget)
        trainers.append(interrupted)
        split = max(1, updates // 2)
        actual = [interrupted.step().task_ids for _ in range(split)]
        checkpoint = interrupted.checkpoint()
        lost_ids = interrupted.step().task_ids if split < updates else ()
        # Roll back one completed physical update and also discard a pending delivery.
        if split + 1 < updates:
            source.next_batch()
        interrupted.finish("INTERRUPTED")
        recovered_source = DeliverySource(
            manifest,
            out / "restart",
            workers=2,
            prefetch=16,
            mode="cache",
            batch_datasets=batch_datasets,
            storage_bytes=storage_bytes,
            cache_bytes=min(2**30, storage_bytes),
        )
        resumed = Trainer.resume(
            checkpoint, out / "restart" / "training", source=recovered_source, budget=budget
        )
        trainers.append(resumed)
        actual.extend(resumed.step().task_ids for _ in range(split, updates))
        resumed.checkpoint()
        state_agreement = compare_training_states(
            {"model": baseline.model.state_dict(), "optimizer": baseline.optimizer.state_dict()},
            {"model": resumed.model.state_dict(), "optimizer": resumed.optimizer.state_dict()},
        )
        original_events = read_events(out / "baseline" / "events.jsonl")
        restart_events = read_events(out / "restart" / "events.jsonl")
        by_key = {e["key"]: e["content"] for e in original_events if e["event"] == "delivered"}
        contents_equal = all(
            by_key[e["key"]] == e["content"] for e in restart_events if e["event"] == "delivered"
        )
        spec = manifest.tasks[0]
        task = generate_requested_task(spec.request, spec.request.start).task
        good = out / "faults" / "good.zip"
        save_group(
            good, [(spec.request.start, task)], max_bytes=min(storage_bytes, spec.request.max_bytes)
        )
        incomplete = good.with_name("incomplete.zip")
        shutil.copyfile(good, incomplete)
        corrupt = good.with_name("corrupt.zip")
        shutil.copyfile(good.with_suffix(".json"), corrupt.with_suffix(".json"))
        corrupt.write_bytes(b"deliberate corrupt archive")
        rejected: list[bool] = []
        for path in (incomplete, corrupt):
            try:
                list(load_group(path))
            except ValueError:
                rejected.append(True)
            else:
                rejected.append(False)
        probe = task.episode().predictor_view()
        baseline.model.eval()
        resumed.model.eval()
        with torch.no_grad():
            a, b = baseline.model(probe).values, resumed.model(probe).values
        result: dict[str, Any] = {
            "batch_datasets": batch_datasets,
            "task_ids_equal": expected == actual,
            "contents_equal": contents_equal,
            "model_optimizer_equal": state_agreement["matches"],
            "maximum_difference": state_agreement["maximum_difference"],
            "state_differences": state_agreement["differences"],
            "predictions_equal": bool(torch.allclose(a, b, rtol=1e-5, atol=1e-6)),
            "rng_exact": torch.equal(baseline.rng.get_state(), resumed.rng.get_state()),
            "source_state_equal": baseline_source.state_dict() == recovered_source.state_dict(),
            "incomplete_rejected": rejected[0],
            "corrupt_rejected": rejected[1],
            "physical_restart_updates": len(actual) + int(bool(lost_ids)),
            "logical_restart_updates": len(actual),
            "rollback_repeated_task_ids": lost_ids,
            "physical_optimizer_updates": budget.read()["updates"],
            "expected_physical_optimizer_updates": 2 * updates + int(bool(lost_ids)),
            "rollback_accounted": budget.read()["updates"] == 2 * updates + int(bool(lost_ids)),
            "expected_task_ids": expected,
            "actual_task_ids": actual,
            "rtol": 1e-5,
            "atol": 1e-6,
            "method": "explicit interruption with pending task; not a hosted disconnect",
        }
        checks = (
            "rollback_accounted",
            "task_ids_equal",
            "contents_equal",
            "model_optimizer_equal",
            "predictions_equal",
            "rng_exact",
            "source_state_equal",
            "incomplete_rejected",
            "corrupt_rejected",
        )
        result["status"] = "PASS" if all(result[key] for key in checks) else "FAIL"
        write_json(out / "recovery.json", result)
        return result
    finally:
        for trainer in trainers:
            trainer.finish()
        budget.pause()
