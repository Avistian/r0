"""P1 scalar-target row boundaries and label permutation, without I1 extra transforms."""

import json
from dataclasses import asdict, dataclass, replace
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from r0.modules.priors.lib.causal_limits import CausalLimits
from r0.modules.priors.lib.function_metadata import admit_function_metadata
from r0.modules.priors.lib.linear import LinearRecipe
from r0.modules.priors.lib.representatives import encode, record_fingerprint
from r0.modules.priors.lib.tabicl_conversion_math import boundary_labels
from r0.modules.priors.lib.training_task import TrainingTask

if TYPE_CHECKING:
    from r0.modules.priors.lib.recipe_types import Recipe

_VERSION = "p1-sampled-class-boundaries-r0-v1"


@dataclass(frozen=True, slots=True)
class PaperClassBoundaryRecipe:
    base: "Recipe"
    classes: int
    replacement: bool
    fit_scope: str
    limits: CausalLimits = CausalLimits()
    version: str = _VERSION

    def __post_init__(self) -> None:
        base_task = getattr(self.base, "task", self.base)
        if (
            self.version != _VERSION
            or type(base_task) is not LinearRecipe
            or base_task.task_type != "regression"
            or type(self.classes) is not int
            or not 2 <= self.classes <= 100
            or type(self.replacement) is not bool
            or self.fit_scope not in ("population", "context")
            or type(self.limits) is not CausalLimits
        ):
            raise ValueError(
                "paper boundaries require regression source and explicit class/fit policies"
            )
        rows = base_task.rows if self.fit_scope == "population" else base_task.context_rows
        if not self.replacement and self.classes - 1 > rows:
            raise ValueError("insufficient fitting rows for boundaries without replacement")
        cells = base_task.rows * (base_task.features + self.classes + 16)
        if cells * 8 > self.limits.parameters or cells * 256 > self.limits.working_bytes:
            raise ValueError("paper boundary resource limit exceeded")

    @property
    def task(self) -> LinearRecipe:
        base_task = getattr(self.base, "task", self.base)
        assert isinstance(base_task, LinearRecipe)
        return replace(
            base_task,
            task_type="binary" if self.classes == 2 else "multiclass",
            classes=self.classes,
            noise_ratio=0,
            separation=1,
            class_offsets=(),
        )


def paper_boundaries_from_dict(
    data: dict[str, Any], limits: CausalLimits
) -> PaperClassBoundaryRecipe:
    from r0.modules.priors.lib.generate import recipe_from_dict

    admit_function_metadata(data, limits)
    raw = dict(data)
    raw["base"] = recipe_from_dict(raw["base"], limits=limits)
    raw["limits"] = CausalLimits(**raw.get("limits", {}))
    result = PaperClassBoundaryRecipe(**raw)
    replace(result, limits=limits)
    return result


def generate_paper_boundaries(
    recipe: PaperClassBoundaryRecipe, *, seed: int, task_id: int, device: str = "cpu"
) -> TrainingTask:
    from r0.modules.priors.lib.generate import generate_task

    if device != "cpu":
        raise ValueError("paper boundary conversion requires CPU")
    source = generate_task(recipe.base, seed=seed, task_id=task_id, device=device)
    if source.task_type != "regression" or source.observation_truth is not None:
        raise ValueError("paper boundary source must be unobserved scalar regression")
    rng = np.random.default_rng(int(record_fingerprint((_VERSION, seed, task_id)), 16))
    population = (
        np.arange(len(source.targets))
        if recipe.fit_scope == "population"
        else source.context_indices.numpy()
    )
    selected = population[
        rng.choice(len(population), recipe.classes - 1, replace=recipe.replacement)
    ]
    boundaries = source.targets[selected.tolist()].numpy()
    raw_labels = boundary_labels(source.targets.numpy(), boundaries)
    permutation = rng.permutation(recipe.classes)
    labels = torch.tensor(permutation[raw_labels], dtype=torch.int64)
    one_hot = torch.nn.functional.one_hot(labels, recipe.classes).to(torch.float64)
    fit = {
        "fit_scope": recipe.fit_scope,
        "fit_rows": population.tolist(),
        "sampled_rows": selected.tolist(),
        "boundaries": boundaries.tolist(),
        "permutation": permutation.tolist(),
        "ties": "strict-greater",
        "replacement": recipe.replacement,
        "class_count": "caller-explicit; source p(Nc) not inferred",
    }
    source_id = record_fingerprint((source.source_task_id, _VERSION, fit))
    card = {
        "family": "p1-class-boundaries",
        "version": _VERSION,
        "source_record": json.loads(source.recipe_json),
        "source_mechanism": json.loads(source.mechanism_json),
        "continuous_targets": source.targets.numpy().tolist(),
        "fit": fit,
        "score_semantics": "one-hot realized labels; not conditional posterior",
        "source_scope": "P1 4.5; population source-shaped; context r0 adaptation",
    }
    admit_function_metadata(card, recipe.limits)
    record = {
        key: value
        for key, value in json.loads(source.recipe_json).items()
        if key in ("seed", "task_id", "execution")
    }
    record["recipe"] = asdict(recipe)
    record["execution"] = {**record["execution"], "implementation": _VERSION}
    return replace(
        source,
        task_type=recipe.task.task_type,
        targets=labels,
        scores=one_hot[:, 1:] if recipe.classes == 2 else one_hot,
        probabilities=None,
        classes=tuple(f"class-{i}" for i in range(recipe.classes)),
        source_task_id=source_id,
        episode_id=record_fingerprint((source_id, source.episode_id)),
        target_origin="adapter-v1",
        recipe_json=encode(record),
        mechanism_json=encode(card),
    )
