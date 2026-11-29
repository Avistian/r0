"""Retained scale hyperpriors for explicit Gaussian edge innovations."""

import math
from dataclasses import asdict, dataclass, replace
from typing import Any

import numpy as np

from r0.modules.priors.lib.activation_sampling import finite_number
from r0.modules.priors.lib.causal_limits import CausalLimits
from r0.modules.priors.lib.converted_causal_records import ConvertedCausalRecipe
from r0.modules.priors.lib.converted_decoding import converted_recipe_from_dict
from r0.modules.priors.lib.edge_innovation_expansion import (
    EdgeInnovationExpansion,
    EdgeSource,
    edge_source_nodes,
    expand_edge_innovations,
)
from r0.modules.priors.lib.function_metadata import admit_function_metadata
from r0.modules.priors.lib.functional_causal import FunctionalCausalRecipe
from r0.modules.priors.lib.functional_causal_decoding import (
    functional_recipe_from_dict,
    functional_record,
)
from r0.modules.priors.lib.generator_snapshot import GeneratorSnapshot, snapshot_generator
from r0.modules.priors.lib.joint_function_admission import function_record_cost
from r0.modules.priors.lib.linear import LinearRecipe
from r0.modules.priors.lib.raw_draw_capture import RawDrawLedger
from r0.modules.priors.lib.raw_draw_records import RawDrawLimits, RawDrawRecord
from r0.modules.priors.lib.sampled_graph_decoding import construction_matches

_RAW_LIMITS = RawDrawLimits()
_LIMITS = CausalLimits()


@dataclass(frozen=True, slots=True)
class EdgeInnovationPrior:
    low: float = 0.01
    high: float = 1.0
    law: str = "log_uniform"
    scope: str = "edge"
    version: str = "edge-innovation-prior-r0-v1"

    def __post_init__(self) -> None:
        if (
            self.version != "edge-innovation-prior-r0-v1"
            or not finite_number(self.low)
            or not finite_number(self.high)
            or not 0 <= self.low <= self.high
            or self.law not in ("constant", "uniform", "log_uniform")
            or self.law == "constant"
            and self.low != self.high
            or self.law == "log_uniform"
            and self.low <= 0
            or self.scope not in ("shared", "node", "edge", "channel")
        ):
            raise ValueError("edge innovation prior requires explicit finite scale law and scope")


@dataclass(frozen=True, slots=True)
class SampledEdgeInnovations:
    prior: EdgeInnovationPrior
    expansion: EdgeInnovationExpansion
    initial: GeneratorSnapshot
    final: GeneratorSnapshot
    raw: tuple[RawDrawRecord, ...]
    raw_limits: RawDrawLimits
    version: str = "sampled-edge-innovations-r0-v1"

    @property
    def task(self) -> LinearRecipe:
        return self.expansion.runtime.task

    @property
    def runtime(self) -> EdgeSource:
        return self.expansion.runtime

    def with_task(self, task: LinearRecipe) -> "SampledEdgeInnovations":
        source = replace(self.expansion.source, task=task)
        return replace(self, expansion=expand_edge_innovations(source, self.expansion.scales))

    def validate_replay(self) -> None:
        sampled_edge_innovations_from_dict(asdict(self), limits=self.runtime.limits)


def sample_edge_innovations(
    source: EdgeSource,
    prior: EdgeInnovationPrior,
    *,
    rng: np.random.Generator,
    raw_limits: RawDrawLimits = _RAW_LIMITS,
) -> SampledEdgeInnovations:
    if type(prior) is not EdgeInnovationPrior or type(raw_limits) is not RawDrawLimits:
        raise ValueError("edge innovations require frozen prior and raw limits")
    if type(source) not in (FunctionalCausalRecipe, ConvertedCausalRecipe):
        raise ValueError("edge innovations require an authored functional or converted recipe")
    zeros = tuple(
        tuple((0.0,) * n.function.output_width for _ in n.parents)
        for n in edge_source_nodes(source)
    )
    baseline = expand_edge_innovations(source, zeros)
    numbers, storage = function_record_cost((prior, baseline), source.limits)
    if storage + 2 * raw_limits.state_bytes >= source.limits.working_bytes:
        raise ValueError("edge envelope snapshot budget exceeded before sampling")
    effective = replace(
        raw_limits,
        numbers=min(raw_limits.numbers, source.limits.parameters - numbers),
        working_bytes=min(raw_limits.working_bytes, source.limits.working_bytes - storage),
    )
    initial = snapshot_generator(rng, byte_limit=effective.state_bytes)
    ledger = RawDrawLedger(limits=effective)
    with ledger.transactions({"edge-scales": rng}) as (streams, capture):
        stream = streams["edge-scales"]
        retained: dict[tuple[int, ...], tuple[float, ...]] = {}
        scales: list[tuple[tuple[float, ...], ...]] = []
        for i, node in enumerate(edge_source_nodes(source)):
            edges: list[tuple[float, ...]] = []
            for j, _ in enumerate(node.parents):
                key = () if prior.scope == "shared" else (i,) if prior.scope == "node" else (i, j)
                count = node.function.output_width if prior.scope == "channel" else 1
                if key not in retained:
                    if prior.law == "constant":
                        values = np.full(count, prior.low, dtype=np.float64)
                    else:
                        unit = capture.draw(
                            stream,
                            owner=("edge-scales", *(str(k) for k in key)),
                            role="scale",
                            distribution="uniform",
                            shape=(count,),
                            parameters=(("low", 0.0), ("high", 1.0)),
                        )
                        values = (
                            np.exp((1 - unit) * math.log(prior.low) + unit * math.log(prior.high))
                            if prior.law == "log_uniform"
                            else (1 - unit) * prior.low + unit * prior.high
                        )
                    if not np.isfinite(values).all() or np.any(values < 0):
                        raise ValueError("nonfinite edge scales; no clipping or retry")
                    retained[key] = tuple(float(v) for v in values)
                chosen = retained[key]
                edges.append(
                    chosen if prior.scope == "channel" else chosen * node.function.output_width
                )
            scales.append(tuple(edges))
        result = SampledEdgeInnovations(
            prior,
            expand_edge_innovations(source, tuple(scales)),
            initial,
            snapshot_generator(stream, byte_limit=effective.state_bytes),
            capture.freeze(),
            raw_limits,
        )
        function_record_cost(result, source.limits)
        return result


def sampled_edge_innovations_from_dict(
    data: dict[str, Any], *, limits: CausalLimits = _LIMITS
) -> SampledEdgeInnovations:
    try:
        admit_function_metadata(data, limits)
        fields = functional_record(data, SampledEdgeInnovations)
        if fields.get("version") != "sampled-edge-innovations-r0-v1":
            raise ValueError("unsupported edge innovation envelope")
        expansion = functional_record(fields["expansion"], EdgeInnovationExpansion)
        source = (
            converted_recipe_from_dict(expansion["source"], limits=limits)
            if expansion["source"].get("version") == "converted-causal-v1"
            else functional_recipe_from_dict(expansion["source"], limits=limits)
        )
        if type(source) not in (FunctionalCausalRecipe, ConvertedCausalRecipe):
            raise ValueError("unsupported edge innovation source")
        admit_function_metadata(data, source.limits)
        prior = EdgeInnovationPrior(**functional_record(fields["prior"], EdgeInnovationPrior))
        raw_limits = RawDrawLimits(**fields["raw_limits"])
        # Reject malformed edge geometry before restoring caller-supplied state.
        scales = tuple(tuple(tuple(s) for s in edges) for edges in expansion["scales"])
        expected = expand_edge_innovations(source, scales)
        if not construction_matches(expected, expansion):
            raise ValueError("edge expansion differs from its declared source and scales")
        initial = GeneratorSnapshot(**fields["initial"])
        result = sample_edge_innovations(
            source,
            prior,
            rng=initial.restore(byte_limit=raw_limits.state_bytes),
            raw_limits=raw_limits,
        )
        if not construction_matches(result, data):
            raise ValueError("edge innovations differ from complete sampling replay")
        return result
    except (KeyError, TypeError, OverflowError, RecursionError) as error:
        raise ValueError("malformed edge innovation envelope") from error
