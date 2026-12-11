"""Explicit bounded production adaptations of the editable family catalog."""

from dataclasses import asdict
from typing import Any, cast

from r0.modules import priors as p
from r0.modules.generation.lib.family_components import dataset_family_components


def production_family_components() -> dict[str, Any]:
    """Retain every family; disclose adaptations instead of retrying refused draws.

    This is a candidate construction envelope, not hardware qualification. The
    larger admission budget must be covered by host RAM separately for each
    concurrent producer. Exact-GP and fitted-family row domains remain enforced
    by their existing constructors. Callers retain editable shape controls.
    """
    catalog = dataset_family_components()
    limits = asdict(p.CausalLimits(parameters=8_000_000, working_bytes=8 * 1024**3))
    raw_limits = asdict(p.RawDrawLimits(numbers=8_000_000, working_bytes=2 * 1024**3))

    def bind_limits(value: Any) -> None:
        if isinstance(value, dict):
            for key, child in cast(dict[str, Any], value).items():
                if key == "limits" and isinstance(child, dict) and "parameters" in child:
                    value[key] = dict(limits)
                elif key == "raw_limits" and isinstance(child, dict):
                    value[key] = dict(raw_limits)
                else:
                    bind_limits(child)
        elif isinstance(value, (tuple, list)):
            for child in cast(list[Any] | tuple[Any, ...], value):
                bind_limits(child)

    for entry in catalog.values():
        bind_limits(entry["mechanism"])
        entry["production_profile"] = "bounded-production-candidate-v2"
        entry["causal_limits"] = dict(limits)
        entry["qualification"] = "REQUIRES_WORKLOAD_MEASUREMENT"
        entry["adaptations"] = [
            "8 GiB construction admission and 8M parameter budget",
            "2 GiB raw-record budget where the constructor exposes raw_limits",
            "No failed-draw replacement; existing family domains still apply",
        ]
    controls = catalog["network/hyperprior"]["mechanism"]["construction"]["controls"]
    hyper = controls["source"]["hyperprior"]
    hyper.update(
        depth=asdict(p.NetworkScalarPrior("integer-uniform", 1, 3)),
        width=asdict(p.NetworkScalarPrior("integer-uniform", 4, 16)),
        weight_scale=asdict(p.NetworkScalarPrior("log-uniform", 0.1, 2.0)),
        max_hidden_blocks=3,
        max_hidden_width=16,
    )
    catalog["network/hyperprior"]["adaptations"].append(
        "Replace unbounded P1 TNLU with depth integer-uniform 1..3, width "
        "integer-uniform 4..16 and weight-scale log-uniform 0.1..2; not paper parity"
    )
    i2 = catalog["graph/source-i2"]["mechanism"]["construction"]["controls"]["request"]
    i2["proposals"]["max_nodes"] = 8
    i2["geometry"]["topology"]["nodes"] = 8
    catalog["graph/source-i2"]["adaptations"].append(
        "I2 node-count prior range 2..8 instead of 2..32; bounded production adaptation"
    )
    return catalog
