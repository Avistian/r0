"""Explicit bounded production adaptations of the editable family catalog."""

from dataclasses import asdict
from typing import Any, cast

from r0.modules import priors as p
from r0.modules.generation.lib.family_components import dataset_family_components


def production_family_components(*, profile: str = "original") -> dict[str, Any]:
    """Retain every family; disclose adaptations instead of retrying refused draws.

    This is a candidate construction envelope, not hardware qualification. The
    larger admission budget must be covered by host RAM separately for each
    concurrent producer. Exact-GP and fitted-family row domains remain enforced
    by their existing constructors. Callers retain editable shape controls.
    The opt-in bounded-activations-v1 profile changes eligible base geometry
    activation laws; it is not an all-family finite-output guarantee.
    """
    if profile not in (
        "original",
        "bounded-activations-v1",
        "calibrated-graph-v1",
        "bounded-fanin-v1",
        "mitra-fit128-v1",
    ):
        raise ValueError("unknown production profile")
    catalog = dataset_family_components()
    limits = asdict(p.CausalLimits(parameters=8_000_000, working_bytes=8 * 1024**3))
    raw_limits = asdict(p.RawDrawLimits(numbers=8_000_000, working_bytes=2 * 1024**3))

    def bind_limits(value: Any, admission: dict[str, int] = limits) -> None:
        if isinstance(value, dict):
            for key, child in cast(dict[str, Any], value).items():
                if key == "limits" and isinstance(child, dict) and "parameters" in child:
                    value[key] = dict(admission)
                elif key == "raw_limits" and isinstance(child, dict):
                    value[key] = dict(raw_limits)
                else:
                    bind_limits(child, admission)
        elif isinstance(value, (tuple, list)):
            for child in cast(list[Any] | tuple[Any, ...], value):
                bind_limits(child, admission)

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
    if profile == "bounded-fanin-v1":
        for entry in catalog.values():
            controls = entry["mechanism"].get("construction", {}).get("controls", {})
            source = controls.get("source", controls)
            if (
                source.get("topology") in ("geometry", "attachment-geometry", "motif-geometry")
                and "composition" not in source
                and "pipeline_prior" not in source
            ):
                source["version"] = "geometry-graph-bounded-fanin-v1"
                entry["production_profile"] = profile
                entry["adaptations"].append(
                    "Retain the longest suffix of at most two sampled parents and 512 input "
                    "channels per node. Refuse an oversized final parent."
                )
    if profile == "calibrated-graph-v1":
        for entry in catalog.values():
            entry["production_profile"] = profile
            controls = entry["mechanism"].get("construction", {}).get("controls", {})
            source = controls.get("source", controls)
            if (
                source.get("topology") in ("geometry", "attachment-geometry", "motif-geometry")
                and "composition" not in source
                and "pipeline_prior" not in source
            ):
                source["version"] = "geometry-graph-calibrated-v1"
                entry["adaptations"].append("Account separately for graph fit and emission peaks")
            else:
                entry["adaptations"].append("This family's resource policy is unchanged")
    if profile == "bounded-activations-v1":
        i2_entry = catalog["graph/source-i2"]
        aggregate_limits = {**limits, "working_bytes": 16 * 1024**3}
        bind_limits(i2_entry["mechanism"], aggregate_limits)
        i2_entry["causal_limits"] = aggregate_limits
        i2_entry["adaptations"].append(
            "16 GiB per-producer construction admission for I2 combined retained-record "
            "and runtime accounting; host RAM must separately cover concurrent producers"
        )
        for entry in catalog.values():
            entry["production_profile"] = profile
            controls = entry["mechanism"].get("construction", {}).get("controls", {})
            source = controls.get("source", controls)
            geometry = None
            if source.get("topology") == "tabicl-i2-geometry":
                geometry = source["request"]["geometry"]
            elif (
                source.get("topology") in ("geometry", "attachment-geometry", "motif-geometry")
                and "composition" not in source
                and "pipeline_prior" not in source
            ):
                geometry = source
            if geometry is not None:
                geometry["version"] = "geometry-graph-bounded-activations-v1"
                entry["adaptations"].append(
                    "Versioned bounded activation law for positive exponential, square and "
                    "power descriptors; not the original activation distribution"
                )
            else:
                entry["adaptations"].append("This family's activation law is unchanged")
    if profile == "mitra-fit128-v1":
        for name, entry in catalog.items():
            if name.startswith("fitted-tree/"):
                recipe = entry["mechanism"]["recipe"]
                recipe["version"] = "mitra-fit128-request-r0-v1"
                recipe["plan"]["version"] = "mitra-fit128-plan-r0-v1"
                entry["production_profile"] = profile
                entry["adaptations"].append(
                    "128 independent synthetic fit rows and fresh prediction features "
                    "replayed from the retained RNG and fit"
                )
    return catalog
