"""Frozen variable selection on independent synthetic calibration, never query rows."""

from dataclasses import asdict, dataclass, replace

import numpy as np
import torch

from r0.modules.priors.lib.causal_limits import CausalLimits
from r0.modules.priors.lib.community_selector import (
    CommunitySelection,
    CommunitySelectionPlan,
    admit_community_geometry,
)
from r0.modules.priors.lib.diversity_selector import (
    DiversitySelection,
    DiversitySelectionPlan,
    select_diverse_columns,
)
from r0.modules.priors.lib.entropy_selector import (
    EntropySelection,
    EntropySelectionPlan,
    admit_entropy_geometry,
)
from r0.modules.priors.lib.exact_frozen_record import exact_frozen_equal
from r0.modules.priors.lib.function_metadata import admit_function_metadata
from r0.modules.priors.lib.functional_causal import FunctionalCausalRecipe
from r0.modules.priors.lib.functional_causal_evaluation import (
    evaluate_functional_prefix,
    functional_rng,
)
from r0.modules.priors.lib.functional_prefix import FunctionalPrefix
from r0.modules.priors.lib.joint_point_realization import frozen_matrix
from r0.modules.priors.lib.linear import LinearRecipe
from r0.modules.priors.lib.network_observation_request import (
    NetworkObservationRequest,
)
from r0.modules.priors.lib.network_observation_runtime import compile_observation_runtime
from r0.modules.priors.lib.network_observation_sampling import network_observation_catalog
from r0.modules.priors.lib.representatives import record_fingerprint
from r0.modules.priors.lib.weight_geometry import Matrix


def _admit(
    source: FunctionalCausalRecipe,
    candidates: tuple[tuple[int, int], ...],
    plan: DiversitySelectionPlan | EntropySelectionPlan | CommunitySelectionPlan,
    seed: int,
) -> None:
    if (
        type(source) is not FunctionalCausalRecipe
        or type(plan) not in (DiversitySelectionPlan, EntropySelectionPlan, CommunitySelectionPlan)
        or type(candidates) is not tuple
        or not 1 <= len(candidates) <= 1024
        or len(set(candidates)) != len(candidates)
        or type(seed) is not int
        or not 0 <= seed < 2**63
    ):
        raise ValueError(
            "diverse observations require numeric functional source and explicit identities"
        )
    for ref in candidates:
        if (
            type(ref) is not tuple
            or len(ref) != 2
            or any(type(v) is not int for v in ref)
            or not 0 <= ref[0] < len(source.nodes)
            or not 0 <= ref[1] < source.nodes[ref[0]].function.output_width
        ):
            raise ValueError("diverse observation candidate channel is invalid")
    count = source.task.features + len(source.target)
    cells = plan.calibration_rows * len(candidates)
    if count > len(candidates) or cells > 262144 or cells * count > 16777216:
        raise ValueError("diversity calibration geometry exceeds explicit work bound")
    if type(plan) is EntropySelectionPlan:
        admit_entropy_geometry(plan.calibration_rows, len(candidates))
    community_budget = 0
    if type(plan) is CommunitySelectionPlan:
        admit_community_geometry(plan.calibration_rows, len(candidates), plan)
        community_budget = 64 * len(candidates) ** 2 + 8 * plan.max_levels * len(candidates)
    source.limits.admit_dimensions(
        tuple(n.function.output_width for n in source.nodes),
        tuple(n.parents for n in source.nodes),
        rows=max(source.task.rows, plan.calibration_rows),
        calibration_rows=plan.calibration_rows,
        features=source.task.features,
        outputs=len(source.target),
        extra_parameters=source.admit()["parameters"]
        + 12 * cells
        + 16 * count * len(candidates)
        + community_budget,
        extra_working_channels=2 * plan.calibration_rows
        if type(plan) is EntropySelectionPlan
        else 0,
    )


def _calibration(
    source: FunctionalCausalRecipe,
    candidates: tuple[tuple[int, int], ...],
    plan: DiversitySelectionPlan | EntropySelectionPlan | CommunitySelectionPlan,
    seed: int,
) -> Matrix:
    prefix = FunctionalPrefix(source.nodes, plan.calibration_rows, source.limits)

    def rng(*keys: object) -> np.random.Generator:
        return functional_rng(seed, 0, "diversity-independent-calibration-r0-v1", *keys)

    values = evaluate_functional_prefix(prefix, rng=rng)
    return frozen_matrix(
        torch.stack([values.states[i][:, j] for i, j in candidates], dim=1).numpy()
    )


@dataclass(frozen=True, slots=True)
class DiverseObservationRecipe:
    source: FunctionalCausalRecipe
    candidates: tuple[tuple[int, int], ...]
    plan: DiversitySelectionPlan | EntropySelectionPlan | CommunitySelectionPlan
    seed: int
    calibration: Matrix
    selection: DiversitySelection | EntropySelection | CommunitySelection
    source_identity: str
    network_request: NetworkObservationRequest | None = None
    roles: str = "targets-first-features-after"
    calibration_mode: str = "independent-synthetic-fixed"
    version: str = "diverse-observation-recipe-r0-v1"

    def __post_init__(self) -> None:
        if (
            self.version != "diverse-observation-recipe-r0-v1"
            or self.roles != "targets-first-features-after"
            or self.calibration_mode != "independent-synthetic-fixed"
            or type(self.selection)
            not in (DiversitySelection, EntropySelection, CommunitySelection)
        ):
            raise ValueError(
                "diverse observations require their explicit roles and calibration mode"
            )
        _admit(self.source, self.candidates, self.plan, self.seed)
        admit_function_metadata(asdict(self), self.source.limits)
        if self.source_identity != record_fingerprint(asdict(self.source)):
            raise ValueError("diverse observation source identity differs")
        if self.network_request is not None:
            request = self.network_request
            if type(request) is not NetworkObservationRequest:
                raise ValueError("diverse network source requires its complete request")
            if (
                request.profile != "r0-propagated-block-v1"
                or request.target != "internal"
                or request.selection != "unrestricted"
                or request.feature_order != "preserved"
            ):
                raise ValueError(
                    "diversity network selection requires unrestricted preserved internal channels"
                )
            targets = tuple(range(request.outputs))
            features = tuple(range(request.outputs, request.outputs + request.features))
            compiled = compile_observation_runtime(request, features, targets, self.source.task)
            catalog = network_observation_catalog(request)
            if (
                compiled != self.source
                or tuple((c.node, c.channel) for c in catalog) != self.candidates
            ):
                raise ValueError("diverse network catalog or source differs from retained request")
        if self.calibration != _calibration(self.source, self.candidates, self.plan, self.seed):
            raise ValueError("diverse observation calibration differs from retained source stream")
        expected = select_diverse_columns(
            self.calibration,
            self.source.task.features + len(self.source.target),
            self.plan,
            seed=self.seed,
            kinds=("continuous",) * len(self.candidates),
        )
        if not exact_frozen_equal(self.selection, expected):
            raise ValueError("diverse observation selected channels or centers differ")
        self.runtime.admit()

    @property
    def task(self) -> LinearRecipe:
        return self.source.task

    @property
    def limits(self) -> CausalLimits:
        return self.source.limits

    @property
    def runtime(self) -> FunctionalCausalRecipe:
        outputs = len(self.source.target)
        refs = tuple(self.candidates[i] for i in self.selection.indices)
        return replace(self.source, target=refs[:outputs], observed=refs[outputs:])


def diverse_observation_with_task(
    graph: DiverseObservationRecipe, task: LinearRecipe
) -> DiverseObservationRecipe:
    if task.features != graph.task.features or (
        task.classes if task.task_type == "multiclass" else 1
    ) != len(graph.source.target):
        raise ValueError("paired task cannot change frozen diversity selection geometry")
    source = replace(graph.source, task=task)
    return replace(graph, source=source, source_identity=record_fingerprint(asdict(source)))


def select_diverse_observations(
    source: FunctionalCausalRecipe,
    candidates: tuple[tuple[int, int], ...],
    plan: DiversitySelectionPlan | EntropySelectionPlan | CommunitySelectionPlan,
    *,
    seed: int,
) -> DiverseObservationRecipe:
    _admit(source, candidates, plan, seed)
    calibration = _calibration(source, candidates, plan, seed)
    selected = select_diverse_columns(
        calibration,
        source.task.features + len(source.target),
        plan,
        seed=seed,
        kinds=("continuous",) * len(candidates),
    )
    return DiverseObservationRecipe(
        source, candidates, plan, seed, calibration, selected, record_fingerprint(asdict(source))
    )


def select_diverse_network_observations(
    request: NetworkObservationRequest,
    task: LinearRecipe,
    plan: DiversitySelectionPlan | EntropySelectionPlan | CommunitySelectionPlan,
    *,
    seed: int,
) -> DiverseObservationRecipe:
    """Use the existing propagated-channel catalog; legacy random/window rules stay untouched."""
    if (
        request.profile != "r0-propagated-block-v1"
        or request.target != "internal"
        or request.selection != "unrestricted"
        or request.feature_order != "preserved"
    ):
        raise ValueError(
            "diversity network selection requires the explicit r0 internal-channel profile"
        )
    catalog = network_observation_catalog(request)
    # Placeholder readouts only make an admitted frozen source. Selection replaces
    # both roles jointly, without reuse or overlap, on independent synthetic rows.
    targets = tuple(range(request.outputs))
    features = tuple(range(request.outputs, request.outputs + request.features))
    source = compile_observation_runtime(request, features, targets, task)
    result = select_diverse_observations(
        source, tuple((c.node, c.channel) for c in catalog), plan, seed=seed
    )
    return replace(result, network_request=request)
