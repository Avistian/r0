"""Five-stream atomic Gamma vocabulary selection and typed graph materialization."""

from dataclasses import asdict, dataclass, replace

import numpy as np

from r0.modules.priors.lib.converted_graph_sampling import sample_converted_graph
from r0.modules.priors.lib.gamma_cardinality import (
    SampledGammaCardinality,
    sample_gamma_cardinality,
)
from r0.modules.priors.lib.gamma_converted_request import GammaConvertedRequest
from r0.modules.priors.lib.generator_snapshot import GeneratorSnapshot, snapshot_generator
from r0.modules.priors.lib.linear import LinearRecipe
from r0.modules.priors.lib.raw_draw_capture import raw_transactions
from r0.modules.priors.lib.sampled_converted_graph import SampledConvertedGraph
from r0.modules.priors.lib.sampled_graph_decoding import construction_matches


@dataclass(frozen=True, slots=True)
class GammaConvertedGraph:
    request: GammaConvertedRequest
    cardinalities: tuple[SampledGammaCardinality, ...]
    graph: SampledConvertedGraph
    initial: tuple[GeneratorSnapshot, ...]
    final: tuple[GeneratorSnapshot, ...]
    version: str = "sampled-gamma-converted-r0-v1"

    @property
    def task(self) -> LinearRecipe:
        return self.graph.task

    def validate_replay(self) -> None:
        if self.version != "sampled-gamma-converted-r0-v1" or len(self.initial) != 5:
            raise ValueError("Gamma converted graph requires version and five streams")
        streams = [
            s.restore(byte_limit=self.request.template.raw_limits.state_bytes) for s in self.initial
        ]
        result = sample_gamma_converted_graph(
            self.request,
            cardinality_rng=streams[0],
            named_rng=streams[1],
            raw_rng=streams[2],
            calibration_rng=streams[3],
            fit_rng=streams[4],
        )
        if not construction_matches(result, asdict(self)):
            raise ValueError("Gamma converted graph differs from complete replay")

    def with_task(self, task: LinearRecipe) -> "GammaConvertedGraph":
        child = self.graph.with_task(task)
        request = replace(
            self.request,
            template=replace(
                self.request.template, context_rows=task.context_rows, split=task.split
            ),
        )
        return replace(self, graph=child, request=request)


def sample_gamma_converted_graph(
    request: GammaConvertedRequest,
    *,
    cardinality_rng: np.random.Generator,
    named_rng: np.random.Generator,
    raw_rng: np.random.Generator,
    calibration_rng: np.random.Generator,
    fit_rng: np.random.Generator,
) -> GammaConvertedGraph:
    if type(request) is not GammaConvertedRequest:
        raise ValueError("Gamma converted sampling requires its frozen request")
    request.resolve(tuple(p.maximum for p in request.priors))
    cap = request.template.raw_limits
    initial = tuple(
        snapshot_generator(r, byte_limit=cap.state_bytes)
        for r in (cardinality_rng, named_rng, raw_rng, calibration_rng, fit_rng)
    )
    with raw_transactions(
        {
            "cardinality": cardinality_rng,
            "named": named_rng,
            "raw": raw_rng,
            "calibration": calibration_rng,
            "fit": fit_rng,
        },
        None,
    ) as (streams, _):
        counts = tuple(
            sample_gamma_cardinality(p, rng=streams["cardinality"], raw_limits=cap)
            for p in request.priors
        )
        child = sample_converted_graph(
            request.resolve(tuple(c.count for c in counts)),
            named_rng=streams["named"],
            raw_rng=streams["raw"],
            calibration_rng=streams["calibration"],
            fit_rng=streams["fit"],
        )
        return GammaConvertedGraph(
            request,
            counts,
            child,
            initial,
            tuple(snapshot_generator(r, byte_limit=cap.state_bytes) for r in streams.values()),
        )
