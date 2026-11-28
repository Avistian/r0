"""Sampled policies retain the complete GP source, reference and stream custody."""

from dataclasses import asdict, dataclass

from r0.modules.priors.lib.causal_limits import CausalLimits
from r0.modules.priors.lib.generator_snapshot import GeneratorSnapshot
from r0.modules.priors.lib.gp_policy_reference import GPPolicyReference
from r0.modules.priors.lib.gp_root_intervention import GPRootIntervention, GPRootInterventionSource
from r0.modules.priors.lib.raw_draw_records import RawDrawRecord
from r0.modules.priors.lib.typed_policy_records import TypedInterventionBounds
from r0.modules.priors.lib.typed_policy_request import TypedInterventionPolicyRequest


@dataclass(frozen=True, slots=True)
class SampledGPRootPolicy:
    source: GPRootInterventionSource
    request: TypedInterventionPolicyRequest
    selected: tuple[int, ...]
    bounds: tuple[TypedInterventionBounds, ...]
    reference: GPPolicyReference | None
    runtime: GPRootIntervention
    initial: tuple[GeneratorSnapshot, ...]
    final: tuple[GeneratorSnapshot, ...]
    raw: tuple[RawDrawRecord, ...]
    limits: CausalLimits
    version: str = "sampled-gp-root-policy-v1"

    @property
    def task(self):
        return self.runtime.task

    @property
    def original(self):
        return self.runtime.original

    def validate_replay(self) -> None:
        from r0.modules.priors.lib.gp_policy_decoding import gp_policy_from_dict

        gp_policy_from_dict(asdict(self), limits=self.limits)
