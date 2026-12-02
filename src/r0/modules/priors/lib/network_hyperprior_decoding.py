"""Strict profile request decoding and replay of both scalar and network custody."""

from typing import Any, cast

from r0.modules.priors.lib.causal_limits import CausalLimits
from r0.modules.priors.lib.function_metadata import admit_function_metadata
from r0.modules.priors.lib.generator_snapshot import GeneratorSnapshot
from r0.modules.priors.lib.network_decoding import array, decode_network_request, record
from r0.modules.priors.lib.network_hyperprior_records import (
    NetworkDropoutHyperpriorRequest,
    NetworkHyperpriorRequest,
    NetworkSharedOutputHyperpriorRequest,
    SampledHyperpriorNetwork,
)
from r0.modules.priors.lib.network_hyperprior_sampling import sample_hyperprior_network
from r0.modules.priors.lib.network_scalar_priors import (
    NetworkBetaIntegerPrior,
    NetworkBetaPrior,
    NetworkGammaPrior,
    NetworkScalarPrior,
)
from r0.modules.priors.lib.sampled_graph_decoding import construction_matches


def hyperprior_request_from_dict(data: Any, *, limits: CausalLimits) -> NetworkHyperpriorRequest:
    admit_function_metadata(data, limits)
    cls: type[NetworkHyperpriorRequest] = NetworkHyperpriorRequest
    if type(data) is dict:
        version = cast(dict[str, Any], data).get("version")
        if version == "network-dropout-hyperprior-request-v1":
            cls = NetworkDropoutHyperpriorRequest
        elif version == "network-shared-output-hyperprior-v1":
            cls = NetworkSharedOutputHyperpriorRequest
    values = record(data, cls)
    values["template"] = decode_network_request(values["template"], limits)
    for name in ("depth", "width", "weight_scale", "bias_scale") + (
        ("dropout",) if cls is NetworkDropoutHyperpriorRequest else ()
    ):
        if values[name] is None and name == "bias_scale":
            continue
        if type(values[name]) is not dict:
            raise ValueError("network scalar prior must be a record")
        prior_cls = {
            "network-beta-prior-v1": NetworkBetaPrior,
            "network-beta-integer-prior-v1": NetworkBetaIntegerPrior,
            "network-gamma-prior-v1": NetworkGammaPrior,
        }.get(values[name].get("version"), NetworkScalarPrior)
        prior = record(values[name], prior_cls)
        prior["choices"] = array(prior["choices"])
        values[name] = prior_cls(**prior)
    return cls(**values)


def decode_hyperprior_network(data: Any, limits: CausalLimits) -> SampledHyperpriorNetwork:
    admit_function_metadata(data, limits)
    values = record(data, SampledHyperpriorNetwork)
    request = hyperprior_request_from_dict(values["profile"], limits=limits)
    initial = array(values["initial"])
    if len(initial) != 2:
        raise ValueError("profiled network requires two child streams")
    streams = [
        GeneratorSnapshot(**record(s, GeneratorSnapshot)).restore(
            byte_limit=request.template.raw_limits.state_bytes
        )
        for s in (values["hyper_initial"], *initial)
    ]
    result = sample_hyperprior_network(
        request, hyper_rng=streams[0], named_rng=streams[1], raw_rng=streams[2]
    )
    if not construction_matches(result, data):
        raise ValueError("profiled network archive differs from full scalar/network replay")
    return result
