"""Class-frequency adapters retain their regression source and fitted population."""

import json
import platform
from dataclasses import asdict, dataclass, replace
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import torch

from r0.modules.priors.lib.causal_limits import CausalLimits
from r0.modules.priors.lib.class_frequency import (
    ClassFrequencyPrior,
    SupportRankClassPrior,
    apply_class_frequencies,
    class_frequency_prior_from_dict,
    fit_class_frequencies,
)
from r0.modules.priors.lib.function_metadata import admit_function_metadata
from r0.modules.priors.lib.functional_causal_evaluation import functional_rng
from r0.modules.priors.lib.linear import LinearRecipe
from r0.modules.priors.lib.population_task_semantics import (
    population_task_record,
    validate_population_task,
)
from r0.modules.priors.lib.raw_draw_records import RawDrawLimits
from r0.modules.priors.lib.recursive_population_records import population_identity
from r0.modules.priors.lib.representatives import encode, record_fingerprint
from r0.modules.priors.lib.training_task import TrainingTask

if TYPE_CHECKING:
    from r0.modules.priors.lib.recipe_types import Recipe

_LIMITS = CausalLimits()
_VERSION = "class-frequency-task-r0-v1"


@dataclass(frozen=True, slots=True)
class ClassFrequencyRecipe:
    base: "Recipe"
    prior: ClassFrequencyPrior
    population: str = "support"
    limits: CausalLimits = _LIMITS
    raw_limits: RawDrawLimits = RawDrawLimits()
    version: str = _VERSION

    def __post_init__(self) -> None:
        task = getattr(self.base, "task", self.base)
        if (
            self.version != _VERSION
            or isinstance(self.base, ClassFrequencyRecipe)
            or not isinstance(task, LinearRecipe)
            or task.task_type != "regression"
            or type(self.prior) not in (ClassFrequencyPrior, SupportRankClassPrior)
            or type(self.prior) is SupportRankClassPrior
            and self.population != "support"
            or self.population not in ("support", "population")
            or type(self.limits) is not CausalLimits
            or type(self.raw_limits) is not RawDrawLimits
        ):
            raise ValueError(
                "class frequency recipe requires an original regression source and fit policy"
            )
        _ = self.task
        classes = len(self.prior.concentration)
        # Include probability tensors and source/copy/fit custody, before source generation.
        if (
            task.rows * (task.features + classes + 16) * 8 > self.limits.parameters
            or task.rows * (task.features + classes + 16) * 256 + 8 * 1024**2
            > self.limits.working_bytes
        ):
            raise ValueError("class frequency task aggregate resource limits exceeded")

    @property
    def task(self) -> LinearRecipe:
        task = getattr(self.base, "task", self.base)
        assert isinstance(task, LinearRecipe)
        classes = len(self.prior.concentration)
        return replace(
            task,
            task_type="binary" if classes == 2 else "multiclass",
            classes=classes,
            noise_ratio=0.0,
            separation=1.0,
            class_offsets=(),
        )


def class_frequency_recipe_from_dict(
    data: dict[str, Any], *, limits: CausalLimits = _LIMITS
) -> ClassFrequencyRecipe:
    from r0.modules.priors.lib.generate import recipe_from_dict

    admit_function_metadata(data, limits)
    try:
        if set(data) != set(ClassFrequencyRecipe.__dataclass_fields__):
            raise ValueError("class frequency recipe fields differ")
        if type(data["base"]) is not dict:
            raise ValueError("class frequency base must be an object")
        base_data = cast(dict[str, Any], data["base"])
        if base_data.get("version") == _VERSION:
            raise ValueError("nested class frequency recipe is unsupported")
        prior = data["prior"]
        if set(prior) != {"concentration", "version"}:
            raise ValueError("class frequency prior fields differ")
        result = ClassFrequencyRecipe(
            recipe_from_dict(base_data, limits=limits),
            class_frequency_prior_from_dict(prior),
            data["population"],
            CausalLimits(**data["limits"]),
            RawDrawLimits(**data["raw_limits"]),
            data["version"],
        )
        # Apply caller-owned outer caps as well as saved declarations.
        replace(result, limits=limits)
        return result
    except (KeyError, TypeError, RecursionError, OverflowError) as error:
        raise ValueError("malformed class frequency recipe") from error


def generate_class_frequency_task(
    recipe: ClassFrequencyRecipe, *, seed: int, task_id: int, device: str = "cpu"
) -> TrainingTask:
    from r0.modules.priors.lib.generate import generate_task

    population_identity(seed, task_id)
    if device != "cpu":
        raise ValueError("class frequency generation requires CPU")
    base = generate_task(recipe.base, seed=seed, task_id=task_id, device=device)
    if base.task_type != "regression" or base.observation_truth is not None:
        raise ValueError("class frequency source must be unobserved regression")
    indices = (
        base.context_indices if recipe.population == "support" else torch.arange(len(base.targets))
    )
    fit = fit_class_frequencies(
        recipe.prior,
        base.targets[indices].numpy(),
        rng=functional_rng(seed, task_id, "class-frequency-fit-v1"),
        limits=recipe.limits,
        raw_limits=recipe.raw_limits,
    )
    labels = torch.tensor(apply_class_frequencies(fit, base.targets.numpy()), dtype=torch.int64)
    classes = tuple(f"class-{i}" for i in range(len(recipe.prior.concentration)))
    probabilities = torch.nn.functional.one_hot(labels, num_classes=len(classes)).to(torch.float64)
    source = record_fingerprint(
        (base.source_task_id, recipe.version, recipe.population, asdict(fit))
    )
    record = {
        "recipe": asdict(recipe),
        "seed": seed,
        "task_id": task_id,
        "execution": {
            "implementation": recipe.version,
            "device": "cpu",
            "python": platform.python_version(),
            "numpy": np.__version__,
            "torch": str(torch.__version__),
            "cpu_threads": torch.get_num_threads(),
            "cuda": torch.version.cuda,
            "gpu": None,
        },
    }
    card: dict[str, Any] = {
        "family": "class-frequency",
        "version": recipe.version,
        "base": json.loads(base.mechanism_json),
        "base_recipe": json.loads(base.recipe_json),
        "regression_source_task_id": base.source_task_id,
        "regression_targets": [float(v) for v in base.targets],
        "fit_indices": [int(v) for v in indices],
        "frequency_fit": asdict(fit),
        "population": recipe.population,
        "probabilities_semantics": "one-hot realized labels, not conditional class probabilities",
        "source_fidelity": "Dirichlet-prior-with-r0-quantile-coupling",
    }
    admit_function_metadata(card, recipe.limits)
    return replace(
        base,
        source_task_id=source,
        episode_id=record_fingerprint((source, base.episode_id)),
        task_type=recipe.task.task_type,
        targets=labels,
        scores=probabilities[:, 1:] if len(classes) == 2 else probabilities,
        probabilities=probabilities,
        classes=classes,
        target_origin="adapter-v1",
        recipe_json=encode(record),
        mechanism_json=encode(card),
    )


def validate_class_frequency_task(
    task: TrainingTask, *, limits: CausalLimits = _LIMITS
) -> ClassFrequencyRecipe:
    record = population_task_record(task)
    recipe = class_frequency_recipe_from_dict(record["recipe"], limits=limits)
    replay = generate_class_frequency_task(
        recipe, seed=record["seed"], task_id=record["task_id"], device=record["execution"]["device"]
    )
    validate_population_task(task, replay, record)
    return recipe
