"""Emit source-converted labels without substituting sigmoid/softmax adapters."""

import json
from dataclasses import asdict, replace
from typing import Any

import torch

from r0.modules.priors.lib.causal_limits import CausalLimits
from r0.modules.priors.lib.fitted_tree_decoding import fitted_object
from r0.modules.priors.lib.function_metadata import admit_function_metadata
from r0.modules.priors.lib.representatives import encode, record_fingerprint
from r0.modules.priors.lib.tabicl_conversion_decoding import tabicl_conversion_from_dict
from r0.modules.priors.lib.tabicl_converted_mlp import TabICLConvertedMLP
from r0.modules.priors.lib.tabicl_scalar_decoding import tabicl_scalar_mlp_from_dict
from r0.modules.priors.lib.tabicl_scalar_output import (
    emit_validated_tabicl_scalar,
    generate_tabicl_scalar_mlp,
)
from r0.modules.priors.lib.training_features import TrainingFeature
from r0.modules.priors.lib.training_task import TrainingTask


def tabicl_converted_mlp_from_dict(
    data: dict[str, Any], *, limits: CausalLimits
) -> TabICLConvertedMLP:
    admit_function_metadata(data, limits)
    fields = fitted_object(data, TabICLConvertedMLP)
    source = tabicl_scalar_mlp_from_dict(fields["source"], limits=limits)
    original = generate_tabicl_scalar_mlp(
        source, seed=source.population.seed, task_id=source.population.task_id
    )
    conversion = tabicl_conversion_from_dict(
        fields["conversion"], original.inputs.numpy(), original.scores.numpy(), limits=limits
    )
    return TabICLConvertedMLP(source, conversion, fields["version"])


def generate_tabicl_converted_mlp(
    recipe: TabICLConvertedMLP, *, seed: int, task_id: int, device: str = "cpu"
) -> TrainingTask:
    if any(type(v) is not int for v in (seed, task_id)) or (seed, task_id) != (
        recipe.source.population.seed,
        recipe.source.population.task_id,
    ):
        raise ValueError("converted MLP requires its retained table identity")
    original = recipe.validated_source_task()
    if device != "cpu":
        original = emit_validated_tabicl_scalar(
            recipe.source, seed=seed, task_id=task_id, device=device
        )
    return emit_validated_tabicl_conversion(
        recipe, original, seed=seed, task_id=task_id, device=device
    )


def emit_validated_tabicl_conversion(
    recipe: TabICLConvertedMLP, original: TrainingTask, *, seed: int, task_id: int, device: str
) -> TrainingTask:
    """Internal transport assembly using source tensors validated in this operation."""
    config = asdict(recipe)
    record = json.loads(original.recipe_json)
    record["recipe"] = config
    record["execution"]["implementation"] = recipe.version
    classes = recipe.conversion.options.classes
    card = {
        "version": recipe.version,
        "family": "tabicl_converted_mlp",
        "source": json.loads(original.mechanism_json),
        "requested_classes": classes,
        "occupied_classes": sorted(set(recipe.conversion.targets)) if classes else [],
        "scores": "scalar source before finite-table conversion",
        "qualification": "finite float64 conversion; no split repair or source table retries",
    }
    source_id = record_fingerprint((config, seed, task_id))
    return replace(
        original,
        source_task_id=source_id,
        episode_id=record_fingerprint((source_id, recipe.task.split, recipe.task.context_rows)),
        task_type=recipe.task.task_type,
        recipe_json=encode(record),
        mechanism_json=encode(card),
        inputs=torch.tensor(recipe.conversion.features, dtype=torch.float64, device=device),
        targets=torch.tensor(
            recipe.conversion.targets,
            dtype=torch.int64 if classes else torch.float64,
            device=device,
        ),
        probabilities=None,
        classes=tuple(str(i) for i in range(classes)),
        feature_schema=(TrainingFeature(),) * recipe.task.features,
        target_origin="native-variable-v1",
    )
