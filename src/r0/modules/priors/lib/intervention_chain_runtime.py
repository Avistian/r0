"""Fold equation edits and retain last writes to explicit clamp locations."""

from collections.abc import Sequence
from dataclasses import replace

from r0.modules.priors.lib.causal_intervention_records import (
    CausalInterventionRecipe,
    HardIntervention,
    SoftIntervention,
)
from r0.modules.priors.lib.converter_intervention import ConverterHardIntervention
from r0.modules.priors.lib.fitted_population_graph import SupportPopulationFunctionalRecipe
from r0.modules.priors.lib.functional_causal import FunctionalCausalRecipe
from r0.modules.priors.lib.intervention_chain_parameters import apply_policy_parameters
from r0.modules.priors.lib.intervention_chain_records import (
    ChainOrigin,
    ChainPolicyReceipt,
    InterventionChain,
)
from r0.modules.priors.lib.native_vector_intervention import NativeVectorHardIntervention
from r0.modules.priors.lib.typed_policy_locations import PolicyClamp


def chain_runtime(chain: InterventionChain) -> tuple[ChainOrigin, CausalInterventionRecipe | None]:
    return fold_chain_runtime(chain.origin, tuple(step.policy for step in chain.steps))


def fold_chain_runtime(
    origin: ChainOrigin, policies: Sequence[ChainPolicyReceipt]
) -> tuple[ChainOrigin, CausalInterventionRecipe]:
    """Fold ordered numerical/capture changes; source adapters keep their own lineage."""
    graph = origin
    clamps: dict[tuple[object, ...], PolicyClamp] = {}
    mode, population = "matched", 1
    for policy in policies:
        if policy.request.mode == "population":
            mode, population = "population", policy.request.population
        for change in policy.runtime.interventions:
            if isinstance(change, SoftIntervention):
                function = (
                    graph.nodes[change.node].function
                    if isinstance(graph, FunctionalCausalRecipe)
                    else graph.nodes[change.node].equation.function
                )
                assert change.function is not None
                paths = tuple(
                    law.path for law in policy.request.parameter_laws if law.node == change.node
                )
                effective = apply_policy_parameters(
                    function,
                    policy.request.equations[change.node].function,
                    change.function,
                    paths,
                    policy.request.limits,
                )
                graph = CausalInterventionRecipe(
                    graph, (replace(change, function=effective),)
                ).effective_runtime()
            elif isinstance(change, HardIntervention):
                if change.category is not None:
                    clamps[change.node, "category"] = change
                else:
                    locations = (
                        ("state", "readout")
                        if change.location == "state_and_readout"
                        else (change.location,)
                    )
                    for location in locations:
                        for channel, value in zip(change.channels, change.values, strict=True):
                            clamps[change.node, location, channel] = replace(
                                change, channels=(channel,), values=(value,), location=location
                            )
            elif isinstance(change, NativeVectorHardIntervention):
                clamps[change.node, "variable", change.variable] = change
            elif isinstance(change, ConverterHardIntervention):
                clamps[change.node, "capture", change.capture] = change
            else:
                raise ValueError("chain policy contains an unsupported operation")
    # Edited equations are not a new fit. Retain the origin separately and carry
    # its support/query stream contract into subsequent current-basis references.
    if (
        isinstance(graph, FunctionalCausalRecipe)
        and getattr(origin, "population", None) == "support-only"
    ):
        graph = SupportPopulationFunctionalRecipe(
            graph.task, graph.nodes, graph.observed, graph.target, graph.limits
        )
    # A soft-only prefix still needs the population execution namespace.
    if not clamps:
        function = (
            graph.nodes[0].function
            if isinstance(graph, FunctionalCausalRecipe)
            else graph.nodes[0].equation.function
        )
        runtime = CausalInterventionRecipe(
            graph, (SoftIntervention(0, function=function),), mode, population
        )
    else:
        runtime = CausalInterventionRecipe(graph, tuple(clamps.values()), mode, population)
    return graph, runtime
