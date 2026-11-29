"""Verified finite-population balance diagnostics without filtering valid draws."""

import json
from typing import Any

from r0.modules.priors.lib.causal_limits import CausalLimits
from r0.modules.priors.lib.class_frequency_task import validate_class_frequency_task
from r0.modules.priors.lib.training_task import TrainingTask

_LIMITS = CausalLimits()


def class_frequency_diagnostics(
    task: TrainingTask, *, limits: CausalLimits = _LIMITS
) -> dict[str, Any]:
    """Replay first; distinguish sampled masses from finite support/query frequencies."""
    recipe = validate_class_frequency_task(task, limits=limits)
    card = json.loads(task.mechanism_json)
    masses: list[float] = card["frequency_fit"]["probabilities"]
    labels = [int(value) for value in task.targets]
    support = [int(value) for value in task.context_indices]
    query = [int(value) for value in task.query_indices]
    classes = len(task.classes)

    def population(indices: list[int]) -> dict[str, Any]:
        counts = [0] * classes
        for index in indices:
            counts[labels[index]] += 1
        frequencies = [count / len(indices) for count in counts] if indices else None
        return {
            "rows": len(indices),
            "counts": counts,
            "frequencies": frequencies,
            "absent_classes": [task.classes[i] for i, count in enumerate(counts) if not count],
            "single_class": sum(count > 0 for count in counts) == 1,
            "total_variation_from_sampled_masses": (
                sum(abs(value - mass) for value, mass in zip(frequencies, masses, strict=True)) / 2
                if frequencies is not None
                else None
            ),
        }

    support_classes = {labels[index] for index in support}
    unseen = [index for index in query if labels[index] not in support_classes]
    return {
        "version": "class-frequency-diagnostics-v1",
        "source_task_id": task.source_task_id,
        "episode_id": task.episode_id,
        "classes": list(task.classes),
        "concentration": list(recipe.prior.concentration),
        "sampled_masses": masses,
        "fit_population": recipe.population,
        "fit_rows": len(card["fit_indices"]),
        "query_rows_used_for_fit": len(set(card["fit_indices"]) & set(query)),
        "thresholds": card["frequency_fit"]["thresholds"],
        "distinct_thresholds": len(set(card["frequency_fit"]["thresholds"])),
        "all": population(list(range(len(labels)))),
        "support": population(support),
        "query": population(query),
        "query_rows_with_classes_absent_from_support": len(unseen),
        "query_fraction_with_classes_absent_from_support": len(unseen) / len(query)
        if query
        else None,
        "filter_applied": False,
        "probabilities_semantics": card["probabilities_semantics"],
        "downstream_quality": "NOT_MEASURED",
    }
