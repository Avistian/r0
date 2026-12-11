"""Finite public graph diagnostic; --baseline replaces only the metadata cost walker."""

import cProfile
import hashlib
import subprocess
import sys
from typing import Any

import numpy as np

from r0.modules import priors as p

if "--baseline" in sys.argv:
    import r0.modules.priors.lib.joint_function_admission as a

    source = subprocess.check_output(
        [
            "git",
            "show",
            "0600a10ee61a8b0956f8972c57f20e18e5961c2e:src/r0/modules/priors/lib/joint_function_admission.py",
        ],
        text=True,
    )
    namespace: dict[str, Any] = {}
    exec(compile(source, "baseline/joint_function_admission.py", "exec"), namespace)
    a.function_record_cost.__code__ = namespace["function_record_cost"].__code__
functions = p.JointFunctionPrior(
    functions="tree", matrix=p.JointMatrixPrior(families=("gaussian",))
)
request = p.GeometryGraphRequest(
    topology=p.CauchyGraphPrior(nodes=3, offset=1000.0),
    task=p.LinearRecipe(rows=16, context_rows=8, features=2, signal_features=2, active_features=2),
    subsample=False,
    width_prior=p.JointWidthPrior(low=1, high=3),
    calibration_rows=4,
    root_prior=p.JointRootPrior(families=("gaussian",), function=functions),
    function_prior=functions,
)
profile = cProfile.Profile()
with profile:
    recipe = p.sample_geometry_graph(
        request,
        named_rng=np.random.default_rng(114),
        raw_rng=np.random.default_rng(115),
        calibration_rng=np.random.default_rng(116),
        fit_rng=np.random.default_rng(117),
    )
    task = p.generate_task(recipe, seed=19, task_id=7)
print(hashlib.sha256(task.inputs.numpy().tobytes() + task.targets.numpy().tobytes()).hexdigest())
print(
    sum(
        s.callcount
        for s in profile.getstats()
        if not isinstance(s.code, str)
        and s.code.co_filename.endswith("joint_function_admission.py")
        and s.code.co_name == "visit"
    )
)
print(sum(s.inlinetime for s in profile.getstats()))
