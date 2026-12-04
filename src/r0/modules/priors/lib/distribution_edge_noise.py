"""Independent-population standard deviations turn relative edge noise into frozen scales."""

import json
from dataclasses import asdict, dataclass, replace
from typing import Any

import numpy as np
import torch

from r0.modules.priors.lib.causal_limits import CausalLimits
from r0.modules.priors.lib.converted_causal_records import (
    ConvertedCausalRecipe,
    admit_converted_nodes,
)
from r0.modules.priors.lib.converted_decoding import converted_recipe_from_dict
from r0.modules.priors.lib.converted_evaluation import converted_rng, evaluate_converted_nodes
from r0.modules.priors.lib.converted_output import generate_converted
from r0.modules.priors.lib.edge_innovation_expansion import (
    EdgeInnovationExpansion,
    EdgeSource,
    edge_source_nodes,
    expand_edge_innovations,
)
from r0.modules.priors.lib.edge_innovation_sampling import (
    EdgeInnovationPrior,
    sample_edge_innovations,
)
from r0.modules.priors.lib.frozen_function_evaluation import evaluate_frozen_function
from r0.modules.priors.lib.frozen_parent_function import FrozenParentFunction
from r0.modules.priors.lib.function_metadata import admit_function_metadata
from r0.modules.priors.lib.functional_causal import FunctionalCausalRecipe
from r0.modules.priors.lib.functional_causal_decoding import (
    functional_recipe_from_dict,
    functional_record,
)
from r0.modules.priors.lib.functional_causal_evaluation import (
    functional_rng,
    functional_values,
    generate_functional_causal,
)
from r0.modules.priors.lib.joint_function_admission import function_record_cost
from r0.modules.priors.lib.representatives import encode, record_fingerprint
from r0.modules.priors.lib.training_task import TrainingTask


@dataclass(frozen=True, slots=True)
class DistributionScaledEdgeRecipe:
    source: EdgeSource
    prior: EdgeInnovationPrior = EdgeInnovationPrior()
    calibration_rows: int = 256
    calibration_seed: int = 0
    statistic: str = "edge-output-population-std-ddof0"
    version: str = "distribution-scaled-edge-r0-v1"

    def __post_init__(self) -> None:
        if (
            self.version != "distribution-scaled-edge-r0-v1"
            or self.statistic != "edge-output-population-std-ddof0"
            or type(self.source) not in (FunctionalCausalRecipe, ConvertedCausalRecipe)
            or type(self.prior) is not EdgeInnovationPrior
            or type(self.calibration_rows) is not int
            or not 2 <= self.calibration_rows <= 1024
            or type(self.calibration_seed) is not int
            or not 0 <= self.calibration_seed < 2**63
        ):
            raise ValueError("distribution-scaled edges require bounded independent calibration")
        self.prior.__post_init__()
        nodes = edge_source_nodes(self.source)
        channels = sum(len(n.parents) * n.function.output_width for n in nodes)
        zeros = tuple(tuple((0.0,) * n.function.output_width for _ in n.parents) for n in nodes)
        baseline = expand_edge_innovations(self.source, zeros)
        count, storage = function_record_cost((self, baseline, baseline), self.source.limits)
        cost = (
            admit_converted_nodes(
                self.source.nodes,
                self.calibration_rows,
                self.source.limits,
                metadata=(self.source,),
            )
            if isinstance(self.source, ConvertedCausalRecipe)
            else self.source.admit(evaluation_rows=self.calibration_rows)
        )
        if (
            count + self.calibration_rows * channels > self.source.limits.parameters
            or cost["estimated_working_bytes"]
            + 128 * self.calibration_rows * (channels + 1)
            + 4 * storage
            > self.source.limits.working_bytes
        ):
            raise ValueError("distribution-scaled edge calibration exceeds source limits")

    @property
    def task(self):
        return self.source.task


def distribution_edge_from_dict(
    data: object, *, limits: CausalLimits
) -> DistributionScaledEdgeRecipe:
    admit_function_metadata(data, limits)
    fields = functional_record(data, DistributionScaledEdgeRecipe)
    raw = fields["source"]
    fields["source"] = (
        converted_recipe_from_dict(raw, limits=limits)
        if raw.get("version") == "converted-causal-v1"
        else functional_recipe_from_dict(raw, limits=limits)
    )
    fields["prior"] = EdgeInnovationPrior(**functional_record(fields["prior"], EdgeInnovationPrior))
    return DistributionScaledEdgeRecipe(**fields)


def calibrate_edges(
    recipe: DistributionScaledEdgeRecipe,
) -> tuple[EdgeInnovationExpansion, dict[str, Any]]:
    recipe.__post_init__()
    source = recipe.source
    seed = recipe.calibration_seed
    if isinstance(source, ConvertedCausalRecipe):
        values = evaluate_converted_nodes(
            source.nodes,
            recipe.calibration_rows,
            lambda *keys: converted_rng(seed, 0, "edge-scale-calibration", *keys),
            "cpu",
            limits=source.limits,
        ).states
    else:
        values = functional_values(
            source,
            lambda *keys: functional_rng(seed, 0, "edge-scale-calibration", *keys),
            "cpu",
            rows=recipe.calibration_rows,
        )
    sampled = sample_edge_innovations(
        source,
        recipe.prior,
        rng=np.random.default_rng(
            int(record_fingerprint(("relative-edge-multipliers-v1", seed)), 16)
        ),
    )
    standard_deviations: list[tuple[tuple[float, ...], ...]] = []
    populations: list[tuple[tuple[tuple[float, ...], ...], ...]] = []
    scales: list[tuple[tuple[float, ...], ...]] = []
    for i, node in enumerate(edge_source_nodes(source)):
        functions = (
            node.function.children
            if isinstance(node.function, FrozenParentFunction)
            else (node.function,)
        )
        node_std: list[tuple[float, ...]] = []
        node_pop: list[tuple[tuple[float, ...], ...]] = []
        node_scales: list[tuple[float, ...]] = []
        for j, parent in enumerate(node.parents):
            mapped = evaluate_frozen_function(functions[j], values[parent], limits=source.limits)
            sigma = torch.std(mapped, dim=0, correction=0)
            if not torch.isfinite(sigma).all():
                raise ValueError("nonfinite edge feature scale; no clipping or retry")
            row = tuple(float(v) for v in sigma)
            node_std.append(row)
            node_pop.append(tuple(tuple(float(v) for v in row) for row in mapped))
            node_scales.append(
                tuple(a * b for a, b in zip(row, sampled.expansion.scales[i][j], strict=True))
            )
        standard_deviations.append(tuple(node_std))
        populations.append(tuple(node_pop))
        scales.append(tuple(node_scales))
    expansion = expand_edge_innovations(source, tuple(scales))
    return expansion, {
        "standard_deviations": standard_deviations,
        "calibration_edge_outputs": populations,
        "scales": scales,
        "relative_multipliers": sampled.expansion.scales,
        "multiplier_sampling": asdict(sampled),
        "statistic": recipe.statistic,
        "calibration_rows": recipe.calibration_rows,
        "calibration_seed": seed,
        "fit_scope": "independent-frozen-source-population",
    }


def generate_distribution_edges(
    recipe: DistributionScaledEdgeRecipe, *, seed: int, task_id: int, device: str = "cpu"
) -> TrainingTask:
    if device != "cpu" or any(type(v) is not int or not 0 <= v < 2**63 for v in (seed, task_id)):
        raise ValueError("distribution-scaled edge calibration requires CPU")
    expansion, card = calibrate_edges(recipe)
    runtime = expansion.runtime
    task = (
        generate_converted(runtime, seed=seed, task_id=task_id)
        if isinstance(runtime, ConvertedCausalRecipe)
        else generate_functional_causal(runtime, seed=seed, task_id=task_id)
    )
    config = asdict(recipe)
    record = json.loads(task.recipe_json)
    record["recipe"] = config
    record["execution"]["implementation"] = recipe.version
    source = record_fingerprint((config, seed, task_id))
    card.update(
        version=recipe.version,
        family="distribution_scaled_edges",
        source_mechanism=json.loads(task.mechanism_json),
    )
    admit_function_metadata((asdict(recipe), card), recipe.source.limits)
    return replace(
        task,
        source_task_id=source,
        episode_id=record_fingerprint((source, recipe.task.context_rows, recipe.task.split)),
        recipe_json=encode(record),
        mechanism_json=encode(card),
    )
