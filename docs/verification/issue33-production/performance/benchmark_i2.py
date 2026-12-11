import cProfile
import json
import pstats
import sys
import time

import numpy as np

from r0.modules import priors as p
from r0.modules.delivery import content_digest

rows, features = 1024, 100
limits = p.CausalLimits(parameters=64_000_000, working_bytes=32 * 1024**3)
raw = p.RawDrawLimits(numbers=64_000_000, working_bytes=16 * 1024**3)
function = p.JointFunctionPrior(functions="lin")
proposals = p.I2GraphProposalRequest(
    min_nodes=2,
    max_nodes=2,
    groups=(p.FeatureGroup("x", features), p.FeatureGroup("y", 1)),
    offset=1e100,
    subsample=False,
    filter_unpredictable_graphs=True,
    proposal_limit=3,
    limits=limits,
    raw_limits=raw,
)
converted = p.ConvertedGraphRequest(
    p.CauchyGraphPrior(2, proposals.offset),
    ((),) * features,
    ("n", "y"),
    rows=rows,
    context_rows=rows // 2,
    calibration_rows=rows,
    subsample=False,
    width_prior=p.JointWidthPrior(1, 2),
    function_prior=function,
    root_prior=p.JointRootPrior(families=("gaussian",), function=function),
    pipeline_prior=p.JointPipelinePrior(),
    composition=p.ParentCompositionPrior(mode="aggregate", aggregation="sum"),
    converter_prior=p.CategoricalConverterPrior(
        modes=("neighbor_id",),
        function=function,
        embeddings=p.JointRootPrior(families=("gaussian",), function=function),
    ),
    limits=limits,
    raw_limits=raw,
)
request = p.I2TypedBatchRequest(p.I2ConvertedGeometryRequest(proposals, converted))
streams = [np.random.default_rng(s) for s in (8, 2, 5, 6)]
profile = cProfile.Profile()
t = time.monotonic()
if "--profile" in sys.argv:
    profile.enable()
recipe = p.sample_i2_typed_batch(
    request,
    seed=19,
    task_id=23,
    named_rng=streams[0],
    raw_rng=streams[1],
    calibration_rng=streams[2],
    fit_rng=streams[3],
)
a = time.monotonic()
task = p.generate_task(recipe, seed=19, task_id=23)
b = time.monotonic()
profile.disable()
if "--profile" in sys.argv:
    profile.dump_stats(sys.argv[1] + ".pstats")
print(
    json.dumps(
        {
            "sample_seconds": a - t,
            "task_seconds": b - a,
            "shape": list(task.inputs.shape),
            "content_sha256": content_digest(task),
        }
    )
)
if "--profile" in sys.argv:
    pstats.Stats(profile).sort_stats("cumulative").print_stats(30)
