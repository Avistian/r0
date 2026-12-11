import json
import sys
import time

from r0.modules import generation as g
from r0.modules import priors as p

name = sys.argv[1]
kind = sys.argv[2]
catalog = g.production_family_components()
entry = catalog[name]
request = g.dataset_family_request(
    task=p.LinearRecipe(
        task_type=kind, classes={"regression": 0, "binary": 2, "multiclass": 3}[kind]
    ),
    shape=p.TabICLShapeOptions(
        min_features=3, max_features=3, max_seq_len=16, min_train_size=0.5, max_train_size=0.5
    ),
    mechanism=entry["mechanism"],
    seed=173,
    count=1,
    start={"regression": 0, "binary": 1, "multiclass": 2}[kind],
    causal_limits=p.CausalLimits(**entry["causal_limits"]),
    max_bytes=64 * 1024**2,
)
t = time.monotonic()
try:
    item = g.generate_requested_task(request, request.start)
    print(
        json.dumps(
            {
                "family": name,
                "task_type": kind,
                "status": "PASS",
                "seconds": time.monotonic() - t,
                "eligible": item.training_eligible,
            }
        )
    )
except Exception as e:
    print(
        json.dumps(
            {
                "family": name,
                "task_type": kind,
                "status": "ERROR",
                "seconds": time.monotonic() - t,
                "error": str(e),
            }
        )
    )
    raise
