"""Matched recovery and deliberate boundary-failure demonstrations."""

import shutil
import time
from dataclasses import replace
from pathlib import Path
from typing import Any, cast

import torch

from r0.modules.model import TinyLearner
from r0.modules.training.lib.budget import Budget
from r0.modules.training.lib.checkpoints import load_checkpoint, resolve_checkpoint, write_json
from r0.modules.training.lib.contracts import StepRecord, TrainingConfig
from r0.modules.training.lib.sampling import controlled_episode
from r0.modules.training.lib.trainer import Trainer


def _tensors(value: Any) -> list[torch.Tensor]:
    if isinstance(value, torch.Tensor):
        return [value.detach().cpu().clone()]
    if isinstance(value, dict):
        return [
            tensor for item in cast(dict[str, Any], value).values() for tensor in _tensors(item)
        ]
    if isinstance(value, (list, tuple)):
        return [tensor for item in cast(list[Any], value) for tensor in _tensors(item)]
    return []


def _snapshot(trainer: Trainer) -> list[torch.Tensor]:
    return _tensors(
        [trainer.model.state_dict(), trainer.optimizer.state_dict(), trainer.rng.get_state()]
    )


def _step(trainer: Trainer) -> StepRecord:
    if trainer.budget.stopping():
        trainer.checkpoint()
        raise ValueError("budget orderly stop before deadline")
    record = trainer.step()
    if (
        trainer.steps % trainer.config.checkpoint_steps == 0
        or time.monotonic() - trainer.last_checkpoint_time >= trainer.config.checkpoint_seconds
    ):
        trainer.checkpoint()
    return record


def _final_checkpoint(trainer: Trainer) -> Path:
    if trainer.steps == trainer.last_checkpoint_step:
        return resolve_checkpoint(trainer.out)[0]
    return trainer.checkpoint()


def recovery_pair(
    out: Path, config: TrainingConfig, budget: Budget, *, length: int, split: int
) -> dict[str, Any]:
    config = replace(config, max_steps=length, overfit=False)
    original = Trainer(config, out, budget=budget)
    original.checkpoint()
    snapshots: list[list[torch.Tensor]] = []
    expected: list[dict[str, Any]] = []
    for _ in range(length):
        record = _step(original)
        if original.steps > split:
            snapshots.append(_snapshot(original))
            expected.append(
                {
                    "task_ids": record.task_ids,
                    "step": record.step,
                    "tasks": record.tasks,
                    "examples": record.examples,
                    "learning_rate": record.learning_rate,
                }
            )
    _final_checkpoint(original)
    original.finish()
    interrupted = Trainer(config, out / "interrupted", budget=budget)
    for _ in range(split):
        _step(interrupted)
    checkpoint = _final_checkpoint(interrupted)
    interrupted.finish("INTERRUPTED")
    resumed = Trainer.resume(checkpoint, out / "interrupted", budget=budget)
    comparisons: list[dict[str, Any]] = []
    passed = True
    for tensors, counters in zip(snapshots, expected, strict=True):
        record = _step(resumed)
        actual = {
            "task_ids": record.task_ids,
            "step": record.step,
            "tasks": record.tasks,
            "examples": record.examples,
            "learning_rate": record.learning_rate,
        }
        tensor_pass, difference = True, 0.0
        for left, right in zip(tensors, _snapshot(resumed), strict=True):
            difference = max(difference, float((left.double() - right.double()).abs().max()))
            tensor_pass &= bool(torch.allclose(left, right, rtol=1e-5, atol=1e-6))
        rng_exact = torch.equal(tensors[-1], _snapshot(resumed)[-1])
        match = actual == counters and tensor_pass and rng_exact
        passed &= match
        comparisons.append(
            {**actual, "matches": match, "maximum_difference": difference, "rng_exact": rng_exact}
        )
    view = controlled_episode(320099, 0, "regression").predictor_view()
    with torch.no_grad():
        before, after = original.model(view).values, resumed.model(view).values
    prediction_error = float((before - after).abs().max())
    passed &= bool(torch.allclose(before, after, rtol=1e-5, atol=1e-6))
    result = {
        "status": "PASS" if passed else "FAIL",
        "comparisons": comparisons,
        "prediction_maximum_difference": prediction_error,
        "next_source_states_equal": original.source.state_dict() == resumed.source.state_dict(),
    }
    if not result["next_source_states_equal"]:
        result["status"] = "FAIL"
    _final_checkpoint(resumed)
    resumed.finish()
    write_json(out / "recovery.json", result)
    return result


def isolation_check(model: TinyLearner) -> dict[str, Any]:
    episode = controlled_episode(320099, 4, "regression")
    view = episode.predictor_view()
    model.eval()
    with torch.no_grad():
        all_queries = model.inspect(view)
        alone = model(replace(view, queries=view.queries[:1]))
    independent = bool(
        torch.allclose(all_queries.prediction.values[:1], alone.values, rtol=1e-5, atol=1e-6)
    )
    keys = all_queries.tensors["icl.0.weights"].shape[-1]
    return {
        "status": "PASS" if independent and keys == len(view.context) else "FAIL",
        "keys": keys,
        "expected_keys": len(view.context),
        "chunking_equal": independent,
    }


def failure_demonstrations(out: Path, config: TrainingConfig, budget: Budget) -> dict[str, Any]:
    trainer = Trainer(replace(config, max_steps=12), out, budget=budget)
    checkpoint = trainer.checkpoint()
    trainer.step()  # This update is intentionally lost at the recovery boundary.
    lost_ids = trainer.source.state_dict()
    resumed = Trainer.resume(checkpoint, out, budget=budget)
    resumed.step()
    replay = lost_ids == resumed.source.state_dict() and resumed.steps == 1
    clean = isolation_check(resumed.model)

    def leak(_module: torch.nn.Module, args: tuple[Any, ...]) -> tuple[Any, ...]:
        return (args[0], args[0], *args[2:])

    handle = resumed.model.icl[0].register_forward_pre_hook(leak)
    try:
        broken = isolation_check(resumed.model)
    finally:
        handle.remove()
    restored = isolation_check(resumed.model)
    # Retain exactly the files a write interrupted before completion would leave.
    incomplete = out / "checkpoints" / ".pending-interrupted-write"
    incomplete.mkdir()
    shutil.copyfile(checkpoint / "state.json", incomplete / "state.json")
    rejected = False
    try:
        load_checkpoint(incomplete)
    except ValueError:
        rejected = True
    valid_prior = load_checkpoint(checkpoint)["steps"] == 0

    class Unavailable:
        def log(self, data: dict[str, object], *, step: int) -> None:
            raise OSError("deliberate tracking outage")

        def finish(self) -> None:
            raise OSError("deliberate tracking outage")

    resumed.journal.sink = Unavailable()
    for _ in range(9):
        resumed.step()
    resumed.finish()
    trainer.finish("INTERRUPTED")
    tracking_retained = '"event": "tracking_failure"' in resumed.trace_path.read_text()
    passed = (
        replay
        and clean["status"] == "PASS"
        and broken["status"] == "FAIL"
        and restored["status"] == "PASS"
        and rejected
        and valid_prior
        and tracking_retained
    )
    result = {
        "status": "PASS" if passed else "FAIL",
        "replayed_task_state": replay,
        "clean_mask": clean,
        "broken_mask": broken,
        "restored_mask": restored,
        "partial_write_rejected": rejected,
        "prior_checkpoint_usable": valid_prior,
        "tracking_outage_local_records_retained": tracking_retained,
        "partial_write_method": (
            "retained missing-completion-marker fixture; not a hosted disconnect"
        ),
    }
    write_json(out / "failures.json", result)
    return result
