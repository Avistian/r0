"""Small dispatch seam for retained construction envelopes."""

from typing import Any

from r0.modules.priors.lib.causal_limits import CausalLimits
from r0.modules.priors.lib.diverse_observation import DiverseObservationRecipe
from r0.modules.priors.lib.diverse_observation_decoding import diverse_observation_from_dict
from r0.modules.priors.lib.diverse_observation_output import generate_diverse_observations
from r0.modules.priors.lib.edge_innovation_output import generate_edge_innovations
from r0.modules.priors.lib.edge_innovation_sampling import (
    SampledEdgeInnovations,
    sampled_edge_innovations_from_dict,
)
from r0.modules.priors.lib.gamma_converted import GammaConvertedGraph
from r0.modules.priors.lib.gamma_converted_decoding import gamma_converted_from_dict
from r0.modules.priors.lib.gamma_converted_output import generate_gamma_converted
from r0.modules.priors.lib.shared_fit_decoding import shared_population_graph_from_dict
from r0.modules.priors.lib.shared_fit_graph import SharedPopulationGraph
from r0.modules.priors.lib.shared_fit_output import generate_shared_population
from r0.modules.priors.lib.training_task import TrainingTask

ENVELOPE_TYPES = (
    GammaConvertedGraph,
    SampledEdgeInnovations,
    SharedPopulationGraph,
    DiverseObservationRecipe,
)


def decode_construction_envelope(
    data: dict[str, Any], *, limits: CausalLimits
) -> (
    GammaConvertedGraph
    | SampledEdgeInnovations
    | SharedPopulationGraph
    | DiverseObservationRecipe
    | None
):
    if data.get("version") == "diverse-observation-recipe-r0-v1":
        return diverse_observation_from_dict(data, limits=limits)
    if data.get("version") == "shared-population-graph-r0-v1":
        return shared_population_graph_from_dict(data, limits=limits)
    if data.get("version") == "sampled-gamma-converted-r0-v1":
        return gamma_converted_from_dict(data, limits=limits)
    if data.get("version") == "sampled-edge-innovations-r0-v1":
        return sampled_edge_innovations_from_dict(data, limits=limits)
    return None


def generate_construction_envelope(
    recipe: GammaConvertedGraph
    | SampledEdgeInnovations
    | SharedPopulationGraph
    | DiverseObservationRecipe,
    *,
    seed: int,
    task_id: int,
    device: str,
) -> TrainingTask:
    if isinstance(recipe, DiverseObservationRecipe):
        return generate_diverse_observations(recipe, seed=seed, task_id=task_id, device=device)
    if isinstance(recipe, SharedPopulationGraph):
        return generate_shared_population(recipe, seed=seed, task_id=task_id, device=device)
    if isinstance(recipe, GammaConvertedGraph):
        return generate_gamma_converted(recipe, seed=seed, task_id=task_id, device=device)
    return generate_edge_innovations(recipe, seed=seed, task_id=task_id, device=device)
