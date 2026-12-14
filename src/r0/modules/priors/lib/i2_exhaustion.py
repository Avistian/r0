"""Typed failed-candidate evidence, never a fabricated training task."""

from r0.modules.priors.lib.i2_batch_geometry import SampledI2BatchGeometry
from r0.modules.priors.lib.i2_converted_geometry import SampledI2ConvertedGeometry
from r0.modules.priors.lib.i2_geometry import (
    SampledI2Geometry,
    SampledI2ParentGeometry,
    SampledI2PipelineGeometry,
)
from r0.modules.priors.lib.i2_typed_batch_geometry import SampledI2TypedBatch


class I2ProposalExhaustedError(ValueError):
    """Retain the validated proposal envelope for bounded failure persistence."""

    def __reduce__(self) -> tuple[object, ...]:
        """Reconstruct evidence with its original constructor across process workers."""
        from functools import partial

        return (
            partial(type(self), seed=self.seed, task_id=self.task_id),
            (self.recipe,),
            self.__dict__,
        )

    def __init__(
        self,
        recipe: SampledI2Geometry
        | SampledI2BatchGeometry
        | SampledI2ConvertedGeometry
        | SampledI2TypedBatch,
        *,
        seed: int,
        task_id: int,
    ) -> None:
        if type(recipe) not in (
            SampledI2Geometry,
            SampledI2PipelineGeometry,
            SampledI2ParentGeometry,
            SampledI2BatchGeometry,
            SampledI2ConvertedGeometry,
            SampledI2TypedBatch,
        ) or any(type(value) is not int or not 0 <= value < 2**63 for value in (seed, task_id)):
            raise ValueError("I2 exhaustion requires an exact envelope and task identity")
        recipe.validate_custody()
        if not recipe.exhausted or recipe.graph is not None:
            raise ValueError("I2 exhaustion cannot carry an accepted mechanism")
        self.recipe = recipe
        self.seed = seed
        self.task_id = task_id
        super().__init__(
            f"I2 graph proposals exhausted after {len(recipe.proposals.proposals)} attempts"
        )
