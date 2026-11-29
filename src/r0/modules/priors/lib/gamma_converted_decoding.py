"""Bind Gamma vocabulary receipts to complete typed graph replay."""

from r0.modules.priors.lib.causal_limits import CausalLimits
from r0.modules.priors.lib.converted_graph_decoding import converted_request_from_dict
from r0.modules.priors.lib.function_metadata import admit_function_metadata
from r0.modules.priors.lib.functional_causal_decoding import functional_array, functional_record
from r0.modules.priors.lib.gamma_cardinality import GammaCardinalityPrior, SampledGammaCardinality
from r0.modules.priors.lib.gamma_converted import GammaConvertedGraph, sample_gamma_converted_graph
from r0.modules.priors.lib.gamma_converted_request import GammaConvertedRequest
from r0.modules.priors.lib.generator_snapshot import GeneratorSnapshot
from r0.modules.priors.lib.sampled_converted_graph import SampledConvertedGraph
from r0.modules.priors.lib.sampled_graph_decoding import construction_matches

_LIMITS = CausalLimits()


def gamma_converted_request_from_dict(
    data: object, *, limits: CausalLimits = _LIMITS
) -> GammaConvertedRequest:
    admit_function_metadata(data, limits)
    args = functional_record(data, GammaConvertedRequest)
    args["template"] = converted_request_from_dict(args["template"], limits=limits)
    args["feature_priors"] = tuple(
        None if p is None else GammaCardinalityPrior(**functional_record(p, GammaCardinalityPrior))
        for p in functional_array(args["feature_priors"])
    )
    if args["target_prior"] is not None:
        args["target_prior"] = GammaCardinalityPrior(
            **functional_record(args["target_prior"], GammaCardinalityPrior)
        )
    return GammaConvertedRequest(**args)


def gamma_converted_from_dict(
    data: object, *, limits: CausalLimits = _LIMITS
) -> GammaConvertedGraph:
    admit_function_metadata(data, limits)
    fields = functional_record(data, GammaConvertedGraph)
    if fields["version"] != "sampled-gamma-converted-r0-v1":
        raise ValueError("Gamma converted graph version differs")
    request = gamma_converted_request_from_dict(fields["request"], limits=limits)
    counts = functional_array(fields["cardinalities"])
    if len(counts) != len(request.priors):
        raise ValueError("Gamma converted cardinality count differs")
    integers: list[int] = []
    for raw, prior in zip(counts, request.priors, strict=True):
        count = functional_record(raw, SampledGammaCardinality)
        value, integer = prior.realize(count["gamma_unit"])
        if (
            count["version"] != "sampled-gamma-cardinality-r0-v1"
            or type(count["count"]) is not int
            or count["count"] != integer
            or type(count["gamma_value"]) is not float
            or count["gamma_value"] != value
            or not construction_matches(prior, count["prior"])
            or not construction_matches(request.template.raw_limits, count["raw_limits"])
        ):
            raise ValueError("Gamma converted cardinality metadata differs")
        integers.append(integer)
    child = functional_record(fields["graph"], SampledConvertedGraph)
    if not construction_matches(request.resolve(tuple(integers)), child.get("request")):
        raise ValueError("Gamma converted child request differs")
    initial = functional_array(fields["initial"])
    if len(initial) != 5 or len(functional_array(fields["final"])) != 5:
        raise ValueError("Gamma converted graph requires five streams")
    streams = [
        GeneratorSnapshot(**functional_record(s, GeneratorSnapshot)).restore(
            byte_limit=request.template.raw_limits.state_bytes
        )
        for s in initial
    ]
    result = sample_gamma_converted_graph(
        request,
        cardinality_rng=streams[0],
        named_rng=streams[1],
        raw_rng=streams[2],
        calibration_rng=streams[3],
        fit_rng=streams[4],
    )
    if not construction_matches(result, fields):
        raise ValueError("Gamma converted graph differs from complete replay")
    return result
