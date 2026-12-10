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


def tensors(value: Any) -> list[torch.Tensor]:
    if isinstance(value, torch.Tensor):
        return [value.detach().cpu().clone()]
    if isinstance(value, dict):
        return [t for v in cast(dict[str, Any], value).values() for t in tensors(v)]
    if isinstance(value, (list, tuple)):
        return [t for v in cast(list[Any], value) for t in tensors(v)]
    return []


def verify_delivery_recovery(
    manifest: Manifest, config: TrainingConfig, out: Path
) -> dict[str, Any]:
    if (out / "recovery.json").exists():
        raise ValueError("recovery run exists")
    out.mkdir(parents=True, exist_ok=True)
    config = replace(config, max_steps=len(manifest.tasks))
    budget = ExecutionBudget(
        out / "budget.json",
        max_steps=2 * config.max_steps,
        max_seconds=config.max_wall_seconds,
        memory_gib=config.max_memory_gib,
    )
    if config.device == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.75)  # pyright: ignore[reportUnknownMemberType] -- torch stub
    budget.start()
    trainers: list[Trainer] = []
    try:
        baseline_source = DeliverySource(manifest, out / "baseline", prefetch=4)
        baseline = Trainer(
            config, out / "baseline" / "training", source=baseline_source, budget=budget
        )
        trainers.append(baseline)
        expected = [baseline.step().task_ids for _ in manifest.tasks]
        baseline.checkpoint()
        baseline.finish()
        source = DeliverySource(manifest, out / "restart", prefetch=4, mode="cache")
        interrupted = Trainer(config, out / "restart" / "training", source=source, budget=budget)
        trainers.append(interrupted)
        split = max(1, len(manifest.tasks) // 2)
        actual = [interrupted.step().task_ids for _ in range(split)]
        # A delivered but unacknowledged task must not advance checkpoint progress.
        if split < len(manifest.tasks):
            source.next_batch()
        checkpoint = interrupted.checkpoint()
        interrupted.finish("INTERRUPTED")
        recovered_source = DeliverySource(
            manifest, out / "restart", workers=2, prefetch=16, mode="cache"
        )
        resumed = Trainer.resume(
            checkpoint, out / "restart" / "training", source=recovered_source, budget=budget
        )
        trainers.append(resumed)
        actual.extend(resumed.step().task_ids for _ in range(split, len(manifest.tasks)))
        resumed.checkpoint()
        left = tensors([baseline.model.state_dict(), baseline.optimizer.state_dict()])
        right = tensors([resumed.model.state_dict(), resumed.optimizer.state_dict()])
        differences = [
            float((a.double() - b.double()).abs().max()) for a, b in zip(left, right, strict=True)
        ]
        tensor_equal = all(
            torch.allclose(a, b, rtol=1e-5, atol=1e-6) for a, b in zip(left, right, strict=True)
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
        save_group(good, [(spec.request.start, task)], max_bytes=8 * 2**20)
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
            "task_ids_equal": expected == actual,
            "contents_equal": contents_equal,
            "model_optimizer_equal": tensor_equal,
            "maximum_difference": max(differences),
            "predictions_equal": bool(torch.allclose(a, b, rtol=1e-5, atol=1e-6)),
            "rng_exact": torch.equal(baseline.rng.get_state(), resumed.rng.get_state()),
            "source_state_equal": baseline_source.state_dict() == recovered_source.state_dict(),
            "incomplete_rejected": rejected[0],
            "corrupt_rejected": rejected[1],
            "expected_task_ids": expected,
            "actual_task_ids": actual,
            "rtol": 1e-5,
            "atol": 1e-6,
            "method": "explicit interruption with pending task; not a hosted disconnect",
        }
        checks = (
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
