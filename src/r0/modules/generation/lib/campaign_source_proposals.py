"""Explicit fresh I1/I2 candidate cells, preserving older campaign definitions."""

import json
from dataclasses import asdict
from typing import Any, Literal

from r0.modules import priors as p
from r0.modules.generation.lib.construction import GraphConstruction
from r0.modules.generation.lib.coverage import CoverageStratum
from r0.modules.generation.lib.requests import RunRequest
from r0.modules.generation.lib.tabicl_source_construction import source_planning_task


def _cell(
    key: str,
    group: str,
    family: str,
    shape: str,
    task: p.LinearRecipe,
    controls: dict[str, Any],
    *,
    seed: int,
    minimum: int,
    limits: p.CausalLimits,
    version: str,
    task_tag: str | None = None,
) -> CoverageStratum:
    return CoverageStratum(
        key,
        RunRequest(
            task,
            seed,
            1,
            max_seconds=180,
            max_bytes=256 * 1024**2,
            causal_limits=limits,
            construction=GraphConstruction(json.dumps(controls, sort_keys=True), seed=seed),
        ),
        minimum=minimum,
        tags=(
            ("campaign", version),
            ("group", group),
            ("family", family),
            ("shape", shape),
            ("task", task.task_type if task_tag is None else task_tag),
            ("missingness", "none"),
            ("provenance", "source-shaped-r0"),
        ),
    )


def source_proposal_campaign_strata(
    *, seed: int, minimum: int, limits: p.CausalLimits | None, version: str
) -> tuple[CoverageStratum, ...]:
    budget = limits or p.CausalLimits()
    cells: list[CoverageStratum] = []
    for family in ("mlp", "tree", "mix"):
        for causal in (False, True):
            for shape, max_rows, max_features in (("compact", 32, 6), ("larger", 256, 32)):
                for task_name, classes in (("regression", 0), ("binary", 2), ("multiclass", 10)):
                    task = source_planning_task()
                    source = p.TabICLSourceRequest(
                        p.TabICLAddressing(
                            seed, logical_batch_size=256, group_size=4, subgroup_size=2
                        ),
                        p.TabICLShapeOptions(
                            min_seq_len=16,
                            max_seq_len=max_rows,
                            min_features=2,
                            max_features=max_features,
                            min_train_size=0.25,
                            max_train_size=0.75,
                            seq_len_per_gp=True,
                            log_seq_len=shape == "larger",
                            log_n_features=shape == "larger",
                        ),
                        max_classes=classes,
                        mechanism_policy=family,
                        is_causal=causal,
                        limits=budget,
                    )
                    policy = p.TabICLRetryRequest(source)
                    label = f"{shape}.{task_name}.{'causal' if causal else 'noncausal'}"
                    cells.append(
                        _cell(
                            f"source-i1.{family}.{label}",
                            "source-i1",
                            family,
                            label,
                            task,
                            {
                                "topology": "tabicl-retried-source",
                                "version": "tabicl-retry-construction-r0-v1",
                                "task": asdict(task),
                                "request": asdict(policy),
                            },
                            seed=seed,
                            minimum=minimum,
                            limits=budget,
                            version=version,
                            task_tag="regression" if classes == 0 else "sampled-classification",
                        )
                    )
    tasks: tuple[tuple[Literal["regression", "binary", "multiclass"], int], ...] = (
        ("regression", 0),
        ("binary", 2),
        ("multiclass", 3),
    )
    for family in ("lin", "quad", "gp", "tree", "disc", "em", "mlp", "prod"):
        for task_name, classes in tasks:
            task = p.LinearRecipe(
                rows=32,
                context_rows=16,
                features=2,
                signal_features=2,
                active_features=2,
                task_type=task_name,
                classes=classes,
            )
            for mode in ("local", "global", "meta"):
                for filtered in (False, True):
                    function = p.JointFunctionPrior(functions=family)
                    geometry = p.GeometryGraphRequest(
                        p.CauchyGraphPrior(8, 0.0),
                        task,
                        width_prior=p.JointWidthPrior(1, 4),
                        calibration_rows=16,
                        function_prior=function,
                        root_prior=p.JointRootPrior(function=function),
                        mode=mode,
                        limits=budget,
                    )
                    proposal = p.I2GraphProposalRequest(
                        min_nodes=2,
                        max_nodes=8,
                        groups=geometry.groups,
                        mode=mode,
                        filter_unpredictable_graphs=filtered,
                        limits=budget,
                    )
                    policy = p.I2GeometryRequest(proposal, geometry)
                    label = f"{task_name}.{mode}.{'filtered' if filtered else 'unfiltered'}"
                    cells.append(
                        _cell(
                            f"source-i2.{family}.{label}",
                            "source-i2",
                            family,
                            label,
                            task,
                            {
                                "topology": "tabicl-i2-geometry",
                                "version": "i2-geometry-construction-r0-v1",
                                "task": asdict(task),
                                "request": asdict(policy),
                                "engine": "PCG64",
                            },
                            seed=seed,
                            minimum=minimum,
                            limits=budget,
                            version=version,
                        )
                    )
    return tuple(cells)
