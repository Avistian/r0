"""Reconstruct fresh prediction rows from the frozen fit and the prediction stream."""

from dataclasses import asdict, dataclass
from typing import Any

import torch

from r0.modules.priors.lib.causal_limits import CausalLimits
from r0.modules.priors.lib.fitted_population_decoding import population_fit_from_dict
from r0.modules.priors.lib.fitted_population_fit import PopulationTreeFit, admit_population_fit
from r0.modules.priors.lib.fitted_population_plan import PopulationTreePlan
from r0.modules.priors.lib.fitted_tree_decoding import fitted_object
from r0.modules.priors.lib.fitted_tree_evaluation import evaluate_fitted_tree
from r0.modules.priors.lib.generator_snapshot import GeneratorSnapshot
from r0.modules.priors.lib.representatives import record_fingerprint

COMPACT_REQUEST = "mitra-fit128-request-r0-v1"
COMPACT_REALIZED = "mitra-fit128-realized-r0-v1"


def admit_compact(plan: PopulationTreePlan, rows: int, limits: CausalLimits) -> None:
    if type(rows) is not int or not 16 <= rows <= 60000 or not plan.compact:
        raise ValueError("invalid compact Mitra geometry or fit plan")
    admit_population_fit(plan, limits)
    # No prediction rows live in the retained recipe. Charge for the fit,
    # split tables and simultaneous materialization and evaluation of the output.
    values = plan.classes if plan.task == "classification" and plan.family != "gbdt" else 1
    limits.admit_dimensions(
        (plan.input_width, 1),
        ((), ()),
        rows=rows,
        calibration_rows=plan.rows,
        features=plan.input_width,
        outputs=1,
        extra_parameters=plan.tree_bound * plan.nodes_per_tree_bound * (4 + values)
        + 8 * plan.rows * (plan.input_width + 1)
        + 400 * (plan.input_width + 1)
        + 6 * 700,
        extra_working_channels=8 * (plan.classes + 1),
    )


def fingerprint(fit: PopulationTreeFit, rows: int, initial: GeneratorSnapshot) -> str:
    return record_fingerprint((COMPACT_REALIZED, asdict(fit), rows, asdict(initial)))


@dataclass(frozen=True, slots=True)
class CompactMitraPopulation:
    fit: PopulationTreeFit
    rows: int
    initial_rng: GeneratorSnapshot
    digest: str
    feature_policy: str = "shared-fit-feature-laws-r0-v1"

    def __post_init__(self) -> None:
        if (
            type(self.fit) is not PopulationTreeFit
            or not self.fit.plan.compact
            or type(self.rows) is not int
            or not 16 <= self.rows <= 60000
            or type(self.initial_rng) is not GeneratorSnapshot
            or self.feature_policy != "shared-fit-feature-laws-r0-v1"
            or self.digest != fingerprint(self.fit, self.rows, self.initial_rng)
        ):
            raise ValueError("compact Mitra source digest or version differs")

    def materialize(self) -> tuple[torch.Tensor, torch.Tensor]:
        from r0.modules.priors.lib.mitra_population import prediction_features

        x = torch.as_tensor(
            prediction_features(self.fit, self.rows, self.initial_rng.restore(), None)
        )
        return x, evaluate_fitted_tree(self.fit.function, x)

    @property
    def predictions(self) -> torch.Tensor:
        return self.materialize()[1]


def compact_from_dict(data: Any, limits: CausalLimits) -> CompactMitraPopulation:
    fields = fitted_object(data, CompactMitraPopulation)
    fields["fit"] = population_fit_from_dict(fields.get("fit"), limits=limits)
    fields["initial_rng"] = GeneratorSnapshot(
        **fitted_object(fields.get("initial_rng"), GeneratorSnapshot)
    )
    rows = fields.get("rows")
    if type(rows) is not int:
        raise ValueError("compact prediction rows must be an integer")
    admit_compact(fields["fit"].plan, rows, limits)
    return CompactMitraPopulation(**fields)
