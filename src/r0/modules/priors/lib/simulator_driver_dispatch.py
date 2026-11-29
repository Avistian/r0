"""Reuse complete lifecycle replay when extracting a simulator channel."""

from collections.abc import Callable, Sequence
from typing import Any

from r0.modules.priors.lib.causal_limits import CausalLimits
from r0.modules.priors.lib.training_task import TrainingTask


def replay_driver_envelope(
    task: TrainingTask,
    record: dict[str, Any],
    card: dict[str, Any],
    indices: Sequence[int],
    capture: Callable[..., None],
    *,
    limits: CausalLimits,
) -> bool:
    from r0.modules.priors.lib.gp_inspection_dispatch import gp_inspection
    from r0.modules.priors.lib.population_task_semantics import is_population_task_record

    if (
        gp_inspection(task, record["recipe"], indices, capture, component=None, limits=limits)
        is not None
    ):
        return True
    if is_population_task_record(record, card):
        from r0.modules.priors.lib.population_inspection_dispatch import population_inspection_steps

        population_inspection_steps(task, indices, capture, limits=limits)
        return True
    version = record["recipe"].get("version")
    if version == "causal-intervention-v1":
        from r0.modules.priors.lib.causal_intervention_inspection import intervention_steps

        intervention_steps(task, indices, capture, limits=limits)
        return True
    if version == "sampled-intervention-policy-v1":
        from r0.modules.priors.lib.intervention_policy_output import policy_steps

        policy_steps(task, indices, capture, limits=limits)
        return True
    if version == "sampled-typed-intervention-policy-v1":
        from r0.modules.priors.lib.typed_policy_output import typed_policy_steps

        typed_policy_steps(task, indices, capture, limits=limits)
        return True
    return False
