"""Preserve source run restrictions inside a classification adapter."""

from dataclasses import replace
from typing import TYPE_CHECKING

from r0.modules.priors.lib.class_frequency_task import ClassFrequencyRecipe

if TYPE_CHECKING:
    from r0.modules.generation.lib.requests import RunRequest


def validate_frequency_run(request: "RunRequest") -> None:
    if not isinstance(request.recipe, ClassFrequencyRecipe):
        return
    if request.device != "cpu" or request.sampling is not None or request.construction is not None:
        raise ValueError("class frequency wrapper requires CPU and its explicit source recipe")
    # Reuse every base validation, including retained population count/identity
    # guards. The adapter must never turn frozen source rows into a fresh run.
    replace(request, recipe=request.recipe.base, observation=None)
