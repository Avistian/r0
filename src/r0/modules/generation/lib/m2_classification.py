"""Runnable Table 2 outer fixture with caller-declared, unverified profiles."""

import json
from dataclasses import dataclass, replace

from r0.modules.generation.lib.categorical_source import categorical_source_request
from r0.modules.generation.lib.construction import GraphConstruction
from r0.modules.generation.lib.requests import RunRequest
from r0.modules.priors.lib.causal_limits import CausalLimits
from r0.modules.priors.lib.m2_outer_contract import SOURCE, VERSION, WEIGHTS, canonical


@dataclass(frozen=True, slots=True)
class M2ComponentBinding:
    role: str
    request: RunRequest
    profile_id: str
    source_reference: str
    limitations: str


def mitra_v2_classification_request(
    components: tuple[M2ComponentBinding, ...],
    *,
    seed: int,
    count: int,
    selector_seed: int = 0,
    start: int = 0,
    group_size: int = 64,
    max_seconds: float = 60,
    max_bytes: int = 16 * 1024**2,
    causal_limits: CausalLimits | None = None,
    require_fresh: bool = True,
) -> RunRequest:
    """Bind seven explicit profiles; validate outer law, not paper reproduction.

    SCM identity checks establish a structural graph only. In particular, assigning
    the hybrid role does not certify its mechanism portfolio or source hyperpriors.
    """
    if (
        type(components) is not tuple
        or len(components) != 7
        or any(type(c) is not M2ComponentBinding for c in components)
        or {c.role for c in components} != set(WEIGHTS)
    ):
        raise ValueError("M2 fixture requires exactly seven distinct named component bindings")
    base = categorical_source_request(
        tuple((c.role, WEIGHTS[c.role], c.request) for c in components),
        seed=seed,
        count=count,
        selector_seed=selector_seed,
        start=start,
        group_size=group_size,
        max_seconds=max_seconds,
        max_bytes=max_bytes,
        causal_limits=causal_limits,
        require_fresh=require_fresh,
    )
    assert base.construction is not None
    raw = json.loads(base.construction.controls_json)
    raw.update(
        version=VERSION,
        source_contract={
            "source": SOURCE,
            "status": "caller-declared-unverified",
            "profiles": {
                c.role: {
                    "profile_id": c.profile_id,
                    "source_reference": c.source_reference,
                    "limitations": c.limitations,
                }
                for c in components
            },
        },
    )
    return replace(base, construction=GraphConstruction(canonical(raw), selector_seed))
