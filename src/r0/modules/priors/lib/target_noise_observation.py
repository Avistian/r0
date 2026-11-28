"""Target observation receipts and replay against privileged pre-corruption values."""

from typing import TYPE_CHECKING, Any, cast

import numpy as np
import torch

from r0.modules.priors.lib.causal_limits import CausalLimits
from r0.modules.priors.lib.generation_errors import GenerationResourceError
from r0.modules.priors.lib.representatives import encode
from r0.modules.priors.lib.target_noise import (
    TargetNoisePlan,
    draw_target_noise,
    target_noise_from_dict,
)

if TYPE_CHECKING:
    from r0.modules.priors.lib.training_task import TrainingTask


def observe_targets(
    plan: TargetNoisePlan,
    targets: torch.Tensor,
    probabilities: torch.Tensor | None,
    *,
    classes: int,
    seed: int,
    source: dict[str, Any],
    limits: CausalLimits,
    source_origin: str,
    feature_width: int,
) -> tuple[torch.Tensor, torch.Tensor | None, dict[str, Any]]:
    if type(targets) is not torch.Tensor or (
        probabilities is not None and type(probabilities) is not torch.Tensor
    ):
        raise ValueError("target observation requires tensor buffers")
    if source_origin not in ("adapter-v1", "native-variable-v1"):
        raise ValueError("target observation requires a source target origin")
    if (
        65536
        + 128 * targets.numel() * feature_width
        + 64 * (targets.numel() * max(classes, 1) + classes * classes)
        > limits.working_bytes
    ):
        raise GenerationResourceError(
            "combined feature and target observation workspace exceeds limits"
        )
    keys = (seed, source["seed"], source["task_id"])
    if any(type(v) is not int or not 0 <= v < 2**63 for v in keys):
        raise ValueError("target observation identities must be exact bounded integers")
    if (
        targets.device.type != "cpu"
        or probabilities is not None
        and probabilities.device.type != "cpu"
    ):
        raise ValueError("target observation requires CPU buffers")
    values, probs, record = draw_target_noise(
        plan,
        targets.detach().numpy(),
        classes=classes,
        probabilities=None if probabilities is None else probabilities.detach().numpy(),
        rng=np.random.Generator(np.random.PCG64(np.random.SeedSequence([0x54415247, *keys]))),
        limits=limits,
    )
    record["source_target_origin"] = source_origin
    return torch.tensor(values), None if probs is None else torch.tensor(probs), record


def validate_target_observation(
    task: "TrainingTask", record: dict[str, Any], source: dict[str, Any]
) -> None:
    truth = task.observation_truth
    assert truth is not None
    if "target_noise" not in record:
        if (
            truth.source_targets is not None
            or truth.source_probabilities is not None
            or task.target_origin == "observed-target-v1"
        ):
            raise ValueError("unexpected target observation truth or origin")
        return
    raw = record["target_noise"]
    if type(raw) is not dict:
        raise ValueError("target observation receipt must be an object")
    raw = cast(dict[str, Any], raw)
    if set(raw) != {
        "plan",
        "binding",
        "initial",
        "final",
        "events",
        "changed",
        "source_target_origin",
    }:
        raise ValueError("target observation receipt fields differ")
    if truth.source_targets is None or raw.get("source_target_origin") not in (
        "adapter-v1",
        "native-variable-v1",
    ):
        raise ValueError("target observation requires original targets and origin")
    expected, probabilities, expected_record = observe_targets(
        target_noise_from_dict(raw["plan"]),
        truth.source_targets,
        truth.source_probabilities,
        classes=len(task.classes),
        seed=record["seed"],
        source=source,
        limits=CausalLimits(**record["limits"]),
        source_origin=raw["source_target_origin"],
        feature_width=task.inputs.shape[1],
    )
    if (
        task.target_origin != "observed-target-v1"
        or encode(raw) != encode(expected_record)
        or expected.shape != task.targets.shape
        or expected.dtype != task.targets.dtype
        or not torch.equal(task.targets, expected)
        or (probabilities is None) != (task.probabilities is None)
        or probabilities is not None
        and task.probabilities is not None
        and not torch.equal(probabilities, task.probabilities)
    ):
        raise ValueError("observed targets or probabilities differ from retained replay")
