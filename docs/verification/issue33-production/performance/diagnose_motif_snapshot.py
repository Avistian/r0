"""Public-API schema/work diagnostic; do not interpret profiled time as throughput."""

import cProfile
import json

from r0.modules import generation as g
from r0.modules import priors as p

entry = g.production_family_components()["graph/motif"]
request = g.dataset_family_request(
    task=p.LinearRecipe(),
    shape=p.TabICLShapeOptions(
        min_features=64,
        max_features=64,
        max_seq_len=1024,
        min_train_size=0.5,
        max_train_size=0.5,
    ),
    mechanism=entry["mechanism"],
    causal_limits=p.CausalLimits(**entry.get("causal_limits", {})),
    seed=173,
    count=1,
)
profile = cProfile.Profile()
with profile:
    item = g.generate_requested_task(request, 0)
recipe = json.loads(item.task.recipe_json)["recipe"]
report = {
    "family": "graph/motif",
    "rows": 1024,
    "features": 64,
    "seed": 173,
    "construction_calls": sum(
        stat.callcount
        for stat in profile.getstats()
        if not isinstance(stat.code, str)
        and stat.code.co_filename.endswith("/geometry_graph_sampling.py")
        and stat.code.co_name == "sample_geometry_graph"
    ),
    "expected_plan_ascii_bytes": len(json.dumps(recipe, sort_keys=True)),
    "plan_budget_ascii_bytes": 8 * 1024**2,
    "admission": recipe["graph"]["admission"],
    "raw_records": len(recipe["graph"]["raw"]),
    "raw_values": sum(len(record["values"]) for record in recipe["graph"]["raw"]),
    "source_task_id": item.task.source_task_id,
    "shape": list(item.task.inputs.shape),
    "timing": "NOT_MEASURED: concurrent instrumented schema diagnostic",
}
print(json.dumps(report, indent=2))
