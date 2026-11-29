"""A subgroup-bound scalar source and its retained complete-table conversion."""

from dataclasses import dataclass, fields, replace

import numpy as np

from r0.modules.priors.lib.joint_function_admission import function_record_cost
from r0.modules.priors.lib.tabicl_conversion_options import TabICLConversionOptions
from r0.modules.priors.lib.tabicl_conversion_record import (
    SampledTabICLConversion,
    sample_tabicl_conversion,
)
from r0.modules.priors.lib.tabicl_scalar_mlp import TabICLScalarMLP
from r0.modules.priors.lib.tabicl_scalar_output import generate_tabicl_scalar_mlp
from r0.modules.priors.lib.training_task import TrainingTask


@dataclass(frozen=True, slots=True)
class TabICLConvertedMLP:
    source: TabICLScalarMLP
    conversion: SampledTabICLConversion
    version: str = "tabicl-converted-mlp-v1"

    @property
    def task(self):
        classes = self.conversion.options.classes
        return replace(
            self.source.task,
            features=self.conversion.options.max_features,
            task_type="regression" if classes == 0 else "binary" if classes == 2 else "multiclass",
            classes=classes,
        )

    @property
    def limits(self):
        return self.source.limits

    def __post_init__(self) -> None:
        self.validate_custody()

    def validate_custody(self) -> None:
        self.validated_source_task()

    def validated_source_task(self) -> TrainingTask:
        """Validate completely and return fresh local source tensors for this operation."""
        if (
            self.version != "tabicl-converted-mlp-v1"
            or type(self.source) is not TabICLScalarMLP
            or type(self.conversion) is not SampledTabICLConversion
            or type(self.conversion.options) is not TabICLConversionOptions
            or self.conversion.options.multiclass_type
            != self.source.subgroup.group.switch("multiclass_type")
            or any(
                getattr(self.conversion.options.limits, f.name) > getattr(self.limits, f.name)
                for f in fields(self.limits)
            )
        ):
            raise ValueError("converted MLP differs from source group controls or limits")
        count, storage = function_record_cost(self, self.limits)
        graph = self.source.population.base.admit()
        if (
            count + graph["parameters"] > self.limits.parameters
            or 4 * (storage + graph["estimated_working_bytes"]) > self.limits.working_bytes
        ):
            raise ValueError("converted MLP exceeds aggregate limits")
        original = generate_tabicl_scalar_mlp(
            self.source, seed=self.source.population.seed, task_id=self.source.population.task_id
        )
        self.conversion.validate_replay(original.inputs.numpy(), original.scores.numpy())
        _ = self.task  # Validate the emitted task geometry, including padded feature count.
        return original


def convert_tabicl_scalar_mlp(
    source: TabICLScalarMLP,
    options: TabICLConversionOptions,
    *,
    rng: np.random.Generator,
) -> TabICLConvertedMLP:
    """Convert an immutable source table; requested classes are already table-owned."""
    from r0.modules.priors.lib.raw_draw_capture import raw_transactions

    if type(source) is not TabICLScalarMLP or type(options) is not TabICLConversionOptions:
        raise ValueError("converted MLP requires retained source and conversion options")
    original = generate_tabicl_scalar_mlp(
        source, seed=source.population.seed, task_id=source.population.task_id
    )
    with raw_transactions({"conversion": rng}, None) as (streams, _):
        conversion = sample_tabicl_conversion(
            original.inputs.numpy(), original.scores.numpy(), options, rng=streams["conversion"]
        )
        return TabICLConvertedMLP(source, conversion)
