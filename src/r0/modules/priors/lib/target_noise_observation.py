"""Target observation receipts and replay against privileged pre-corruption values."""

from typing import TYPE_CHECKING, Any, cast

import numpy as np
import torch

from r0.modules.priors.lib.causal_limits import CausalLimits
from r0.modules.priors.lib.generation_errors import GenerationResourceError
from r0.modules.priors.lib.representatives import encode
from r0.modules.priors.lib.target_mixture_noise import TargetMixtureNoisePlan
from r0.modules.priors.lib.target_noise import (
    TargetNoisePlan,
    draw_target_noise,
    target_noise_from_dict,
)
from r0.modules.priors.lib.target_transform import target_transform_from_dict
from r0.modules.priors.lib.target_transform_observation import transform_observed_targets

if TYPE_CHECKING:
    from r0.modules.priors.lib.training_task import TrainingTask


def observe_targets(
    plan: TargetNoisePlan | TargetMixtureNoisePlan,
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
    noise_workspace = (
        131072 + 512 * targets.numel() + 1024 * len(plan.components)
        if isinstance(plan, TargetMixtureNoisePlan)
        else 65536 + 64 * (targets.numel() * max(classes, 1) + classes * classes)
    )
    if 128 * targets.numel() * feature_width + noise_workspace > limits.working_bytes:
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


def replay_target_observation(
    task: "TrainingTask", record: dict[str, Any], source: dict[str, Any]
) -> tuple[torch.Tensor, torch.Tensor | None]:
    truth = task.observation_truth
    assert truth is not None
    if not any(stage in record for stage in ("target_noise", "target_transform", "confounding")):
        if (
            truth.source_targets is not None
            or truth.source_probabilities is not None
            or task.target_origin == "observed-target-v1"
        ):
            raise ValueError("unexpected target observation truth or origin")
        return task.targets, task.probabilities
    if truth.source_targets is None:
        raise ValueError("target observation requires original targets")
    expected, probabilities = truth.source_targets, truth.source_probabilities
    limits = CausalLimits(**record["limits"])
    if "target_transform" in record:
        transform = record["target_transform"]
        if type(transform) is not dict:
            raise ValueError("target transform receipt fields differ")
        transform = cast(dict[str, Any], transform)
        expected_fields = {"plan", "binding", "source_target_origin"}
        transform_plan = transform.get("plan")
        if type(transform_plan) is dict and cast(dict[str, Any], transform_plan).get("version") in (
            "support-regression-target-transform-v1",
            "support-quantile-target-r0-v1",
        ):
            expected_fields.add("calibration")
        if set(transform) != expected_fields:
            raise ValueError("target transform receipt fields differ")
        expected, transformed_record = transform_observed_targets(
            target_transform_from_dict(transform["plan"]),
            expected,
            context_indices=task.context_indices,
            task_type=task.task_type,
            limits=limits,
            source_origin=transform["source_target_origin"],
            feature_width=task.inputs.shape[1],
        )
        if encode(transform) != encode(transformed_record):
            raise ValueError("target transform receipt differs from replay")
    if "target_noise" in record:
        raw = record["target_noise"]
        expected_fields = {
            "plan",
            "binding",
            "initial",
            "final",
            "events",
            "changed",
            "source_target_origin",
        }
        if type(raw) is not dict:
            raise ValueError("target observation receipt fields differ")
        raw = cast(dict[str, Any], raw)
        plan = target_noise_from_dict(raw.get("plan"))
        if isinstance(plan, TargetMixtureNoisePlan):
            expected_fields.add("draws")
        if set(raw) != expected_fields:
            raise ValueError("target observation receipt fields differ")
        if (
            "target_transform" in record
            and raw["source_target_origin"] != record["target_transform"]["source_target_origin"]
        ):
            raise ValueError("target observation source origins differ")
        expected, probabilities, expected_record = observe_targets(
            plan,
            expected,
            probabilities,
            classes=len(task.classes),
            seed=record["seed"],
            source=source,
            limits=limits,
            source_origin=raw["source_target_origin"],
            feature_width=task.inputs.shape[1],
        )
        if encode(raw) != encode(expected_record):
            raise ValueError("target observation receipt differs from replay")
    return expected, probabilities


def validate_observed_targets(
    task: "TrainingTask",
    expected: torch.Tensor,
    probabilities: torch.Tensor | None,
    *,
    changed: bool,
) -> None:
    if not changed:
        return
    if (
        task.target_origin != "observed-target-v1"
        or expected.shape != task.targets.shape
        or expected.dtype != task.targets.dtype
        or not torch.equal(task.targets, expected)
        or (probabilities is None) != (task.probabilities is None)
        or probabilities is not None
        and task.probabilities is not None
        and not torch.equal(probabilities, task.probabilities)
    ):
        raise ValueError("observed targets or probabilities differ from retained replay")
