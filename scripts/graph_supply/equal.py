"""Direct 4k × 512 Equal-weight proposal census and online source."""

import argparse
import copy
import hashlib
import json
import time
from dataclasses import asdict, replace
from functools import lru_cache

import numpy as np

from r0.modules.generation import MixtureProposal, TrainingMixture, production_family_components
from r0.modules.priors import scoped_record_costs

from . import forest
from .demand import context_size
from .graph import Refused
from .measure import isolate

VERSION = "equal-weight-512-fp32-v6"
CONTROL = TrainingMixture("control-fp32", rows=4096, context=3072)


@lru_cache(maxsize=1)
def _catalog():
    catalog = production_family_components(profile="calibrated-graph-v1")
    fitted = production_family_components(profile="mitra-fit128-v1")
    for name in catalog:
        if name.startswith("fitted-tree/"):
            catalog[name] = fitted[name]
    return catalog


class Wide(MixtureProposal):
    def component(self):
        return copy.deepcopy(_catalog()[self.family])


def proposal(index, *, classes=None, rows=4096, width=512):
    if (
        type(rows) is not int
        or not 64 <= rows <= 4096
        or type(width) is not int
        or not 1 <= width <= 512
    ):
        raise ValueError("invalid Equal-weight dimensions")
    item = CONTROL.proposal(index)
    return Wide(
        **asdict(
            replace(
                item,
                width=width,
                rows=rows,
                context=context_size(rows),
                classes=item.classes if classes is None else classes,
            )
        )
    )


def census(block=0):
    """First address of each family within each task slot. Fix multiclass to four."""
    count = 12 * len(CONTROL.weights)
    for slot, classes in enumerate((0, 2, 4)):
        first = {}
        for i in range(block * count + slot, (block + 1) * count, 3):
            q = proposal(i, classes=classes)
            first.setdefault(q.family, q)
        if first.keys() != CONTROL.weights.keys():
            raise ValueError("incomplete Equal-weight schedule")
        for family in sorted(first):
            yield first[family]


def composition(q):
    """Retain the complete addressed law, keeping child coefficients in arrays."""
    from r0.modules.generation import selected_recipe
    from r0.modules.priors import CompositeRecipe, composite_table

    request = q.dataset_request(fp32=True)
    recipe = selected_recipe(request, q.index)
    if (
        q.family != "analytic/composition"
        or request.observation
        or not isinstance(recipe, CompositeRecipe)
    ):
        raise ValueError("unexpected composite source")
    x, y = composite_table(recipe, seed=q.seed, task_id=q.index)
    return x.numpy(), y.numpy(), (0,) * q.width


def direct(q):
    """Keep the original three RNG streams. Recreate features from the seed on replay."""
    from r0.modules.priors import (
        CausalLimits,
        MixedFeaturePlan,
        RawDrawLimits,
        RecursiveForestPlan,
        direct_forest_stream,
        evaluate_recursive_forest,
        mixed_feature_draws,
        sample_recursive_forest,
    )

    if not 16 <= q.rows <= 4096 or not 1 <= q.width <= 512 or q.family != "tree/direct-forest":
        raise ValueError("outside direct training envelope")
    labels = (
        dict(
            task="classification",
            classes=q.classes,
            leaf_mean=(),
            leaf_scale=(),
            class_assignment="random-start-cycle",
            tie_break="smallest",
        )
        if q.classes
        else {}
    )
    plan = RecursiveForestPlan(
        input_width=q.width,
        intervals=((-3.0, 3.0),) * q.width,
        version="recursive-forest-plan-fp32-v1",
        **labels,
    )
    limits = CausalLimits(**q.component()["causal_limits"])
    limits.admit_dimensions(
        (q.width,),
        ((),),
        rows=q.rows,
        calibration_rows=q.rows,
        features=q.width,
        outputs=1,
        extra_working_channels=8 * q.width,
    )

    def stream(key):
        return direct_forest_stream(q.seed, q.index, key)

    forest = sample_recursive_forest(
        plan,
        rng=stream("forest"),
        limits=limits,
        raw_limits=RawDrawLimits(**q.component()["mechanism"]["recipe"]["raw_limits"]),
    )
    x, levels = mixed_feature_draws(
        MixedFeaturePlan(version="mitra-mixed-feature-plan-fp32-v1"),
        q.rows,
        q.width,
        stream("features"),
        None,
    )
    y = evaluate_recursive_forest(forest, x, limits=limits)
    order = stream("split-0").permutation(q.rows)
    return x[order], y.reshape(-1)[order], levels


@scoped_record_costs
def geometry(q):
    """Evaluate the just-created immutable graph directly. Rebuild from its address on replay."""
    from r0.modules.generation import resolve_task_construction, select_dataset_family
    from r0.modules.priors import (
        SampledGeometryGraph,
        SampledI2Geometry,
        generate_functional_causal,
    )

    request, _ = select_dataset_family(q.dataset_request(fp32=True), q.index)
    if not q.family.startswith("graph/") or request.observation or request.construction is None:
        raise ValueError("unrecognized geometry profile")
    construction = request.construction
    if json.loads(construction.controls_json)["topology"] == "per-task":
        construction, _ = resolve_task_construction(
            construction, episode_seed=q.seed, task_id=q.index
        )
    graph = construction.build(request.causal_limits, episode_seed=q.seed, task_id=q.index)
    if isinstance(graph, SampledGeometryGraph):
        graph.validate_structure()
    elif isinstance(graph, SampledI2Geometry):
        if graph.exhausted:
            raise Refused("exhausted I2 proposals")
        graph.validate_custody()
    else:
        raise ValueError("unexpected Equal-weight graph type")
    table = generate_functional_causal(graph.runtime, seed=q.seed, task_id=q.index)
    order = np.concatenate((table.context_indices.numpy(), table.query_indices.numpy()))
    return table.inputs.numpy()[order], table.targets.numpy()[order], (0,) * q.width


@scoped_record_costs
def raw(q):
    """Preserve native context order, targets, categorical domains and eligibility."""
    try:
        if q.family == "analytic/composition":
            return composition(q)
        if q.family == "tree/direct-forest":
            return direct(q)
        if q.family.startswith("graph/"):
            return geometry(q)
        table = q.raw(fp32=True)
    except (ValueError, ArithmeticError) as error:
        raise Refused(f"{type(error).__name__} {error}") from error
    order = np.concatenate((table.context_indices.numpy(), table.query_indices.numpy()))
    x = table.inputs.numpy()[order]
    y = table.targets.numpy()[order]
    if (
        x.shape != (q.rows, q.width)
        or len(table.context_indices) != q.context
        or y.shape != (q.rows,)
        or x.dtype != np.float32
        or y.dtype != (np.int64 if q.classes else np.float32)
    ):
        raise ValueError("incorrect Equal-weight shape or precision")
    levels = (
        tuple(
            int(np.nanmax(c)) + 1 if f.kind in ("categorical", "ordinal", "binary") else 0
            for f, c in zip(table.feature_schema, x.T, strict=True)
        )
        if table.feature_schema
        else (0,) * q.width
    )
    return x, y, levels


def admit(q, stats, *, fingerprint=False):
    """Use exactly the same draw, admission and model packing in the census and stream."""
    from . import source

    start = time.monotonic()
    x, y, levels = raw(q)
    stats["raw_s"] = time.monotonic() - start
    if x.shape != (q.rows, q.width) or q.context != context_size(q.rows) or len(levels) != q.width:
        raise ValueError("invalid Equal-weight stress dimensions")
    stats.update(shape=list(x.shape), categories=sum(k > 0 for k in levels))
    if fingerprint:
        digest = hashlib.sha256()
        digest.update(x)
        digest.update(y)
        stats["sha256"] = digest.hexdigest()
    source.screen(x, y, levels, q.classes, q.context, route=False, stats=stats)
    start = time.monotonic()
    table = source.prepare(x, y, levels, q.classes, q.context)
    stats.update(pack_s=time.monotonic() - start, packed=list(table.values.shape))
    return table


def _measure(q):
    stats = {}
    try:
        admit(q, stats, fingerprint=True)
    except Refused as exc:
        if "raw_s" not in stats:
            raise
        stats["outcome"] = str(exc)
    else:
        stats["outcome"] = "accepted"
    return stats


def run(*, workers=1, timeout=300, memory=4096, repeats=1):
    forest.install()
    tasks = (item for b in range(repeats) for item in census(b))
    for q, r in isolate(_measure, tasks, workers=workers, timeout=timeout, memory=memory):
        yield dict(version=VERSION, **asdict(q), **r)


if __name__ == "__main__":
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--timeout", type=int, default=300)
    parser.add_argument("--memory", type=int, default=4096)
    parser.add_argument("--repeats", type=int, default=1)
    args = parser.parse_args()
    torch.set_num_threads(1)
    for record in run(**vars(args)):
        print(json.dumps(record, allow_nan=False), flush=True)
