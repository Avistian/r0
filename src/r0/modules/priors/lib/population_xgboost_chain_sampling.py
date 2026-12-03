"""Append source-bound prefixes without duplicating policy sampling or refitting."""

from copy import deepcopy
from dataclasses import asdict, replace
from typing import Any, cast

import numpy as np

from r0.modules.priors.lib.causal_limits import CausalLimits
from r0.modules.priors.lib.function_metadata import admit_function_metadata
from r0.modules.priors.lib.generator_snapshot import GeneratorSnapshot, snapshot_generator
from r0.modules.priors.lib.intervention_chain_records import (
    MAX_CHAIN_STEPS,
    ChainPolicyReceipt,
    InterventionChainStep,
)
from r0.modules.priors.lib.intervention_chain_sampling import append_policy
from r0.modules.priors.lib.intervention_policy_decoding import complete_record
from r0.modules.priors.lib.population_xgboost_chain_records import (
    PopulationXGBoostInterventionChain,
    ordinary_chain,
)
from r0.modules.priors.lib.population_xgboost_policy_admission import (
    admit_population_xgboost_policy,
)
from r0.modules.priors.lib.representatives import record_fingerprint
from r0.modules.priors.lib.sampled_graph_decoding import construction_matches
from r0.modules.priors.lib.typed_policy_request import TypedInterventionPolicyRequest
from r0.modules.priors.lib.typed_policy_request_decoding import (
    typed_intervention_policy_request_from_dict,
    typed_request_metadata,
)
from r0.modules.priors.lib.xgboost_population_graph import XGBoostPopulationGraph
from r0.modules.priors.lib.xgboost_population_graph_decoding import (
    xgboost_population_graph_from_dict,
)


def append_xgboost_chain(
    parent: XGBoostPopulationGraph | PopulationXGBoostInterventionChain,
    request: TypedInterventionPolicyRequest,
    basis: str,
    streams: tuple[np.random.Generator, ...],
) -> PopulationXGBoostInterventionChain:
    source = parent.source if isinstance(parent, PopulationXGBoostInterventionChain) else parent
    # Admission concerns the original fit and complete query reference; the ordinary
    # sampler below selects actual current parameters/execution for current basis.
    admit_population_xgboost_policy(
        asdict(source), asdict(replace(request, base=source.runtime)), limits=request.limits
    )
    if request.base.task != source.task:
        raise ValueError("population XGBoost chain must retain original task controls")
    inner = append_policy(
        ordinary_chain(parent)
        if isinstance(parent, PopulationXGBoostInterventionChain)
        else source.runtime,
        request,
        basis,
        streams,
    )
    previous = parent.steps if isinstance(parent, PopulationXGBoostInterventionChain) else ()
    parent_id = (
        parent.identity
        if isinstance(parent, PopulationXGBoostInterventionChain)
        else record_fingerprint(asdict(source))
    )
    result = PopulationXGBoostInterventionChain(
        source, (*previous, replace(inner.steps[-1], parent_id=parent_id))
    )
    admit_function_metadata(asdict(result), request.limits)
    admit_function_metadata(asdict(result), source.limits)
    return result


def sample_population_xgboost_chain(
    source: XGBoostPopulationGraph | PopulationXGBoostInterventionChain,
    request: TypedInterventionPolicyRequest,
    *,
    basis: str,
    selection_rng: np.random.Generator,
    value_rng: np.random.Generator,
    calibration_rng: np.random.Generator,
) -> PopulationXGBoostInterventionChain:
    if type(request) is not TypedInterventionPolicyRequest or not isinstance(
        cast(object, source), (XGBoostPopulationGraph, PopulationXGBoostInterventionChain)
    ):
        raise ValueError("population XGBoost chain requires whole source and typed request")
    if basis not in ("origin", "current"):
        raise ValueError("population XGBoost chain requires origin/current basis")
    parent: XGBoostPopulationGraph | PopulationXGBoostInterventionChain
    if isinstance(source, PopulationXGBoostInterventionChain):
        admit_population_xgboost_policy(
            asdict(source.source),
            asdict(replace(request, base=source.source.runtime)),
            limits=request.limits,
        )
        parent = population_xgboost_chain_from_dict(asdict(source), limits=request.limits)
    else:
        admit_population_xgboost_policy(asdict(source), asdict(request), limits=request.limits)
        parent = xgboost_population_graph_from_dict(asdict(source), limits=request.limits)
    streams = (selection_rng, value_rng, calibration_rng)
    if len({id(r) for r in streams}) != 3:
        raise ValueError("population XGBoost chain requires distinct streams")
    staged = tuple(
        snapshot_generator(r, byte_limit=request.raw_limits.state_bytes).restore(
            byte_limit=request.raw_limits.state_bytes
        )
        for r in streams
    )
    result = append_xgboost_chain(parent, request, basis, staged)
    for original, finished in zip(streams, staged, strict=True):
        original.bit_generator.state = deepcopy(finished.bit_generator.state)
    return result


def population_xgboost_chain_from_dict(
    data: Any, *, limits: CausalLimits
) -> PopulationXGBoostInterventionChain:
    try:
        return decode_chain(data, limits=limits)
    except (TypeError, KeyError, AttributeError, IndexError, OverflowError) as error:
        raise ValueError("malformed population XGBoost chain archive") from error


def decode_chain(data: Any, *, limits: CausalLimits) -> PopulationXGBoostInterventionChain:
    admit_function_metadata(data, limits)
    raw = complete_record(data, PopulationXGBoostInterventionChain)
    if raw["version"] != "population-xgboost-intervention-chain-r0-v1":
        raise ValueError("unsupported population XGBoost chain version")
    steps = raw["steps"]
    if type(steps) not in (tuple, list) or not 1 <= len(steps) <= MAX_CHAIN_STEPS:
        raise ValueError("population XGBoost chain step limit")
    for step in steps:
        fields = complete_record(step, InterventionChainStep)
        receipt = complete_record(fields["policy"], ChainPolicyReceipt)
        typed_request_metadata(receipt["request"], limits=limits)
        if type(receipt["initial"]) not in (tuple, list) or len(receipt["initial"]) != 3:
            raise ValueError("population XGBoost chain requires three snapshots")
        # Original-fit admission before any source or policy RNG restore.
        original = deepcopy(receipt["request"])
        source = raw["source"]
        runtime = deepcopy(source["base"])
        for fit in source["fits"]:
            node = runtime["nodes"][fit["node"]]
            node.get("equation", node)["function"] = fit["realization"]["function"]
        original["base"] = runtime
        admit_population_xgboost_policy(source, original, limits=limits)
    parent: XGBoostPopulationGraph | PopulationXGBoostInterventionChain = (
        xgboost_population_graph_from_dict(raw["source"], limits=limits)
    )
    for step in steps:
        request = typed_intervention_policy_request_from_dict(
            step["policy"]["request"], limits=limits
        )
        streams = tuple(
            GeneratorSnapshot(**complete_record(s, GeneratorSnapshot)).restore(
                byte_limit=request.raw_limits.state_bytes
            )
            for s in step["policy"]["initial"]
        )
        parent = append_xgboost_chain(parent, request, step["basis"], streams)
        if not construction_matches(parent.steps[-1], step):
            raise ValueError("population XGBoost chain differs from source-bound replay")
    if not construction_matches(parent, data):
        raise ValueError("population XGBoost chain source differs from replay")
    assert isinstance(parent, PopulationXGBoostInterventionChain)
    return parent
