"""Sequential TabICL activation composition with explicit frozen calibration.

This compiler supplies the activation-before-affine wiring. Architecture, roots,
noise and readout selection remain caller-owned; it is not a full source prior.
"""

from dataclasses import asdict, replace

import numpy as np

from r0.modules.priors.lib.calibrated_activations import calibrate_standardization
from r0.modules.priors.lib.causal_activations import CausalActivation
from r0.modules.priors.lib.causal_limits import CausalLimits
from r0.modules.priors.lib.frozen_function_primitives import FrozenLinearFunction
from r0.modules.priors.lib.functional_causal import FunctionalCausalRecipe
from r0.modules.priors.lib.functional_causal_evaluation import (
    evaluate_functional_prefix,
    functional_rng,
)
from r0.modules.priors.lib.functional_causal_node import FunctionalCausalNode
from r0.modules.priors.lib.functional_prefix import FunctionalPrefix
from r0.modules.priors.lib.joint_function_admission import function_record_cost
from r0.modules.priors.lib.network_innovation_compile import compile_network_innovations
from r0.modules.priors.lib.network_innovation_plan import NetworkInnovationPlan
from r0.modules.priors.lib.network_recipe import NetworkRecipe
from r0.modules.priors.lib.prefix_populations import admit_prefix_populations
from r0.modules.priors.lib.raw_draw_capture import raw_transactions
from r0.modules.priors.lib.representatives import record_fingerprint
from r0.modules.priors.lib.root_populations import RootPopulations
from r0.modules.priors.lib.tabicl_activation_choice import (
    TabICLActivationChoice,
    choose_tabicl_layer_types,
)
from r0.modules.priors.lib.tabicl_selector import select_tabicl_layer_types
from r0.modules.priors.lib.tabicl_selector_layer import realize_tabicl_layer


def compile_tabicl_calibrated_network(
    source: NetworkRecipe,
    plan: NetworkInnovationPlan,
    *,
    calibration_seed: int,
    calibration_task_id: int,
    calibration_rows: int,
    rng: np.random.Generator,
    random_functions: bool = True,
    scale: bool = True,
    diverse: bool = True,
    individual: bool = False,
    profile: str = "pinned-code",
    choice: TabICLActivationChoice | None = None,
    root_populations: RootPopulations | None = None,
    calibration_lifecycle: str = "independent",
) -> FunctionalCausalRecipe:
    """Fit later-block pipelines on one propagated, keyed calibration population.

    The first block is plain affine. Each later block receives the full output
    of the preceding block, including its innovation. All types are selected
    together before numerical parameters. Replaying a prefix preserves upstream
    rows and noise, rather than drawing an unrelated population at each layer.

    Returned statistics are frozen for arbitrary later query identities. The
    caller must enforce an independent or batch calibration lifecycle and retain
    the source construction provenance; this primitive makes no such claim.
    """
    if (
        type(source) is not NetworkRecipe
        or type(plan) is not NetworkInnovationPlan
        or plan.profile != "tabicl-9530bd6-placement"
        or plan.importance
        or any(
            type(v) is not int or not 0 <= v < 2**63
            for v in (calibration_seed, calibration_task_id)
        )
        or type(calibration_rows) is not int
        or not 2 <= calibration_rows < 2**63
        or any(type(v) is not bool for v in (random_functions, scale, diverse, individual))
        or profile not in ("pinned-code", "paper")
    ):
        raise ValueError("invalid sequential TabICL calibration controls")
    if any(e.activation != CausalActivation() for b in source.function.blocks for e in b.experts):
        raise ValueError("sequential TabICL compiler requires unactivated affine blocks")
    if choice is not None and (
        type(choice) is not TabICLActivationChoice
        or choice.random_functions != random_functions
        or choice.diverse != diverse
    ):
        raise ValueError("TabICL activation choice differs from compiler catalog")
    if calibration_lifecycle not in ("independent", "first-population") or (
        calibration_lifecycle == "first-population"
        and (root_populations is None or calibration_rows != source.task.rows)
    ):
        raise ValueError("first-population calibration requires complete original table roots")
    original, outputs = compile_network_innovations(source, plan)
    with raw_transactions({"activation": rng}, None) as (owned, _):
        nodes, mapped_outputs = calibrate_tabicl_nodes(
            original,
            outputs,
            source.limits,
            retained=(source, plan),
            calibration_seed=calibration_seed,
            calibration_task_id=calibration_task_id,
            calibration_rows=calibration_rows,
            rng=owned["activation"],
            random_functions=random_functions,
            scale=scale,
            diverse=diverse,
            individual=individual,
            profile=profile,
            choice=choice,
            root_populations=root_populations,
            calibration_lifecycle=calibration_lifecycle,
        )
        return FunctionalCausalRecipe(
            source.task,
            nodes,
            source.runtime.observed,
            tuple((mapped_outputs[-1], j) for j in range(source.function.output_width)),
            source.limits,
        )


def calibrate_tabicl_nodes(
    original: tuple[FunctionalCausalNode, ...],
    outputs: tuple[int, ...],
    limits: CausalLimits,
    *,
    retained: tuple[object, ...],
    calibration_seed: int,
    calibration_task_id: int,
    calibration_rows: int,
    rng: np.random.Generator,
    random_functions: bool = True,
    scale: bool = True,
    diverse: bool = True,
    individual: bool = False,
    profile: str = "pinned-code",
    choice: TabICLActivationChoice | None = None,
    root_populations: RootPopulations | None = None,
    calibration_lifecycle: str = "independent",
) -> tuple[tuple[FunctionalCausalNode, ...], tuple[int, ...]]:
    """Calibrate compiled layer outputs before choosing causal readouts."""
    if (
        any(
            type(v) is not int or not 0 <= v < 2**63
            for v in (calibration_seed, calibration_task_id)
        )
        or type(calibration_rows) is not int
        or not 2 <= calibration_rows < 2**63
        or any(type(v) is not bool for v in (random_functions, scale, diverse, individual))
        or profile not in ("pinned-code", "paper")
        or calibration_lifecycle not in ("independent", "first-population")
        or calibration_lifecycle == "first-population"
        and root_populations is None
        or not outputs
        or outputs[0] != 0
        or any(type(i) is not int or not 0 <= i < len(original) for i in outputs)
        or tuple(sorted(set(outputs))) != outputs
    ):
        raise ValueError("invalid latent TabICL calibration controls")
    if choice is not None and (
        type(choice) is not TabICLActivationChoice
        or choice.random_functions != random_functions
        or choice.diverse != diverse
    ):
        raise ValueError("TabICL activation choice differs from compiler catalog")
    # The innovation compiler has checked sequential single-expert geometry and
    # first-affine/noise placement. Insert explicit identity/pipeline nodes before
    # later affines; this avoids storing an entire pipeline as a scalar activation.
    affine_ids = {outputs[i] + 1 for i in range(1, len(outputs) - 1)}
    nodes: list[FunctionalCausalNode] = []
    mapped: dict[int, int] = {}
    activation_ids: list[int] = []
    for old_id, node in enumerate(original):
        parents = tuple(mapped[p] for p in node.parents)
        if old_id in affine_ids:
            width = node.function.input_width
            identity = tuple(tuple(float(i == j) for j in range(width)) for i in range(width))
            activation_ids.append(len(nodes))
            nodes.append(FunctionalCausalNode(parents, FrozenLinearFunction(identity)))
            parents = (len(nodes) - 1,)
        mapped[old_id] = len(nodes)
        nodes.append(replace(node, parents=parents))
    FunctionalPrefix(tuple(nodes), calibration_rows, limits, retained=retained)
    if root_populations is not None:
        admit_prefix_populations(
            FunctionalPrefix(tuple(nodes), calibration_rows, limits), root_populations
        )
        if tuple(i for i, _ in root_populations.populations) != (0,):
            raise ValueError("TabICL sequential calibration requires its single root population")
    widths = tuple(nodes[i].function.output_width for i in activation_ids)
    extra = sum(
        (4 * w + 2 if scale and random_functions else 2 * w + 1)
        + (2 * (w if individual else 1) + 2 if scale else 0)
        + (770 if random_functions else 0)
        for w in widths
    )
    retained = (*retained, tuple(nodes)) + (
        (root_populations,) if root_populations is not None else ()
    )
    parameters, storage = function_record_cost(retained, limits)
    if parameters + extra > limits.parameters or (
        storage + 512 * extra + 128 * calibration_rows * max(widths, default=1)
        > limits.working_bytes
    ):
        raise ValueError("sequential TabICL calibration construction limit exceeded")
    with raw_transactions({"parameters": rng}, None) as (streams, _):
        active = streams["parameters"]
        types = (
            select_tabicl_layer_types(
                len(widths), rng=active, random_functions=random_functions, diverse=diverse
            )
            if widths and choice is None
            else ()
        )
        if choice is not None:
            types = choose_tabicl_layer_types(choice, len(widths), rng=active)
        for index, kind in zip(activation_ids, types, strict=True):
            prefix = FunctionalPrefix(tuple(nodes[: index + 1]), calibration_rows, limits)
            population = evaluate_functional_prefix(
                prefix,
                rng=lambda *keys: functional_rng(calibration_seed, calibration_task_id, *keys),
                root_populations=root_populations,
            )
            sample = population.states[-1].numpy()
            identifier = f"tabicl-sequential:{calibration_seed}:{calibration_task_id}:{index}"
            if root_populations is not None:
                identifier += ":" + record_fingerprint(asdict(root_populations))
            standard = calibrate_standardization(
                sample,
                calibration_id=identifier,
                profile="tabicl-first-population"
                if calibration_lifecycle == "first-population"
                else "tabicl",
                limits=limits,
            )
            pipeline = realize_tabicl_layer(
                sample,
                identifier=identifier,
                standard=standard,
                kind=kind,
                rng=active,
                scale=scale,
                individual=individual,
                profile=profile,
                limits=limits,
            )
            nodes[index] = replace(nodes[index], pipeline=pipeline)
        return tuple(nodes), tuple(mapped[i] for i in outputs)
