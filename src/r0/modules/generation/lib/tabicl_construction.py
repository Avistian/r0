"""Fresh TabICL-shaped XGBoost graphs and source-bound matching without refitting."""

import json
from dataclasses import asdict
from typing import Any

import numpy as np

from r0.modules import priors as p
from r0.modules.generation.lib.construction import GraphConstruction
from r0.modules.priors.lib.functional_causal_decoding import functional_root
from r0.modules.priors.lib.generator_snapshot import snapshot_generator
from r0.modules.priors.lib.sampled_population_xgboost import (
    SampledXGBoostPopulationGraph,
    admit_sampled_population_xgboost,
)
from r0.modules.priors.lib.tabicl_population_tree import tabicl_population_blueprint
from r0.modules.priors.lib.xgboost_population_task import preflight_xgboost_population_record

_VERSION = "tabicl-population-construction-r0-v1"
_ENGINES = ("PCG64", "PCG64DXSM", "Philox", "SFC64", "MT19937")


def _equal(a: Any, b: Any) -> bool:
    return json.dumps(a, sort_keys=True, allow_nan=False) == json.dumps(
        b, sort_keys=True, allow_nan=False
    )


def tabicl_controls(construction: GraphConstruction, limits: p.CausalLimits):
    raw = json.loads(construction.controls_json)
    if set(raw) != {
        "topology",
        "version",
        "task",
        "population",
        "fit_rows",
        "noise_std",
        "pre_sample_noise_std",
        "root",
        "raw_limits",
        "engine",
    } or (
        raw["topology"] != "tabicl-population-tree"
        or raw["version"] != _VERSION
        or type(raw["engine"]) is not str
        or raw["engine"] not in _ENGINES
    ):
        raise ValueError("TabICL construction requires complete known controls and engine")
    task = p.recipe_from_dict(raw["task"], limits=limits)
    if type(task) is not p.LinearRecipe:
        raise ValueError("TabICL construction requires task controls")
    root = None if raw["root"] is None else functional_root(raw["root"], limits=limits)
    budget = p.RawDrawLimits(**raw["raw_limits"])
    options = {
        key: raw[key] for key in ("population", "fit_rows", "noise_std", "pre_sample_noise_std")
    }
    options.update(root=root, limits=limits, raw_limits=budget)
    return raw, task, options


def tabicl_streams(construction: GraphConstruction, *, seed: int, task_id: int):
    if any(type(v) is not int or not 0 <= v < 2**63 for v in (seed, task_id)):
        raise ValueError("TabICL construction requires exact task identities")
    engine = json.loads(construction.controls_json)["engine"]
    return tuple(
        np.random.Generator(getattr(np.random, engine)(s))
        for s in np.random.SeedSequence([0x54414249434C, construction.seed, seed, task_id]).spawn(4)
    )


def tabicl_spec(
    construction: GraphConstruction, limits: p.CausalLimits, *, seed: int, task_id: int
):
    raw, task, options = tabicl_controls(construction, limits)
    streams = tabicl_streams(construction, seed=seed, task_id=task_id)
    base, priors = tabicl_population_blueprint(task, architecture_rng=streams[0], **options)
    # Independent ancestors must not masquerade as the query population.
    fit_seed = (seed + 1) % 2**63 if raw["population"] == "independent-ancestors" else seed
    admit_sampled_population_xgboost(
        base, priors, raw["population"], fit_seed, task_id, limits, options["raw_limits"]
    )
    return raw, task, options, base, priors, streams, fit_seed


def construct_tabicl(
    construction: GraphConstruction, limits: p.CausalLimits, *, seed: int, task_id: int
):
    if json.loads(construction.controls_json).get("topology") == "tabicl-i2-geometry":
        from r0.modules.generation.lib.i2_geometry_construction import construct_i2_geometry

        return construct_i2_geometry(construction, limits, seed=seed, task_id=task_id)
    if json.loads(construction.controls_json).get("topology") == "tabicl-retried-source":
        from r0.modules.generation.lib.tabicl_retry_construction import construct_tabicl_retry

        return construct_tabicl_retry(construction, limits, seed=seed, task_id=task_id)
    if json.loads(construction.controls_json).get("topology") == "tabicl-source":
        from r0.modules.generation.lib.tabicl_source_construction import construct_tabicl_source

        return construct_tabicl_source(construction, limits, seed=seed, task_id=task_id)
    if json.loads(construction.controls_json).get("topology") == "tabicl-fixed-scm":
        from r0.modules.generation.lib.tabicl_scm_construction import construct_fixed_scm

        return construct_fixed_scm(construction, limits, seed=seed, task_id=task_id)
    if json.loads(construction.controls_json).get("topology") == "tabicl-fixed-mlp":
        from r0.modules.generation.lib.tabicl_fixed_construction import construct_fixed_mlp

        return construct_fixed_mlp(construction, limits, seed=seed, task_id=task_id)
    _, task, options, _, _, _, fit_seed = tabicl_spec(
        construction, limits, seed=seed, task_id=task_id
    )
    streams = tabicl_streams(construction, seed=seed, task_id=task_id)
    return p.sample_tabicl_population_tree_graph(
        task,
        seed=fit_seed,
        task_id=task_id,
        architecture_rng=streams[0],
        parameter_rng=streams[1],
        target_rng=streams[2],
        backend_rng=streams[3],
        **options,
    )


def validate_tabicl_request(request: Any) -> None:
    if (
        request.construction is not None
        and json.loads(request.construction.controls_json).get("topology") == "tabicl-i2-geometry"
    ):
        from r0.modules.generation.lib.i2_geometry_construction import i2_controls

        if request.device != "cpu":
            raise ValueError("I2 geometry generation currently requires CPU")
        i2_controls(request.construction, request.causal_limits or p.CausalLimits())
        return
    if (
        request.construction is not None
        and json.loads(request.construction.controls_json).get("topology")
        == "tabicl-retried-source"
    ):
        from r0.modules.generation.lib.tabicl_retry_construction import retry_controls

        if request.device != "cpu":
            raise ValueError("retried TabICL generation currently requires CPU")
        retry_controls(request.construction, request.causal_limits or p.CausalLimits())
        return
    if (
        request.construction is not None
        and json.loads(request.construction.controls_json).get("topology") == "tabicl-source"
    ):
        from r0.modules.generation.lib.tabicl_source_construction import source_controls

        if request.device != "cpu":
            raise ValueError("dynamic TabICL generation currently requires CPU")
        source_controls(request.construction, request.causal_limits or p.CausalLimits())
        return
    if (
        request.construction is not None
        and json.loads(request.construction.controls_json).get("topology") == "tabicl-fixed-scm"
    ):
        from r0.modules.generation.lib.tabicl_scm_construction import fixed_scm_controls

        if request.device != "cpu":
            raise ValueError("TabICL tree/mixed fitting requires CPU")
        fixed_scm_controls(request.construction, request.causal_limits or p.CausalLimits())
        return
    if (
        request.construction is not None
        and json.loads(request.construction.controls_json).get("topology") == "tabicl-fixed-mlp"
    ):
        from r0.modules.generation.lib.tabicl_fixed_construction import fixed_mlp_controls

        fixed_mlp_controls(request.construction, request.causal_limits or p.CausalLimits())
        return
    if (
        request.construction is None
        or json.loads(request.construction.controls_json).get("topology")
        != "tabicl-population-tree"
    ):
        return
    if request.device != "cpu":
        raise ValueError("TabICL population fitting requires CPU")
    tabicl_spec(
        request.construction,
        request.causal_limits or p.CausalLimits(),
        seed=request.seed,
        task_id=request.start,
    )


def tabicl_record_matches(record: dict[str, Any], request: Any, task_id: int) -> bool:
    record = preflight_xgboost_population_record(record)
    limits = request.causal_limits or p.CausalLimits()
    raw, _, options, base, priors, streams, fit_seed = tabicl_spec(
        request.construction, limits, seed=request.seed, task_id=task_id
    )
    graph = p.recipe_from_dict(record["recipe"], limits=limits)
    if type(graph) is not SampledXGBoostPopulationGraph:
        return False
    expected = {
        "base": asdict(base),
        "population": raw["population"],
        "fit_seed": fit_seed,
        "fit_task_id": task_id,
        "limits": asdict(limits),
        "raw_limits": asdict(options["raw_limits"]),
    }
    if not _equal({k: record["recipe"][k] for k in expected}, expected):
        return False
    if not _equal(
        [(node, asdict(sample.prior)) for node, sample in graph.parameter_samples],
        [(node, asdict(prior)) for node, prior in priors],
    ):
        return False
    return (
        (record["seed"], record["task_id"]) == (request.seed, task_id)
        and graph.parameter_samples[0][1].initial_rng == snapshot_generator(streams[1])
        and graph.fits[0].realization.initial_rng
        == tuple(snapshot_generator(r) for r in streams[2:])
    )
