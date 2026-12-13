"""One isolated CPU fitted-tree measurement through the public dataset-family API."""

import argparse
import hashlib
import json
import resource
import time

from r0.modules import generation as g
from r0.modules import priors as p


def check(family, rows, *, fp32=False):
    entry = g.production_family_components(profile="mitra-fit128-v1")["fitted-tree/" + family]
    req = g.dataset_family_request(
        task=p.LinearRecipe(version="linear-fp32-v1" if fp32 else "linear-production-v2"),
        shape=p.TabICLShapeOptions(
            min_features=512,
            max_features=512,
            max_seq_len=rows,
            min_train_size=0.5,
            max_train_size=0.5,
            version="tabicl-9530bd6-shape-large-rows-v1",
        ),
        mechanism=entry["mechanism"],
        seed=173,
        count=1,
        causal_limits=p.CausalLimits(**entry["causal_limits"]),
    )
    start = time.monotonic()
    item = g.generate_requested_task(req, 0)
    seconds = time.monotonic() - start
    task = item.task
    if (
        not item.training_eligible
        or task.inputs.shape != (rows, 512)
        or len(task.context_indices) != rows // 2
    ):
        raise ValueError("incorrect shape, context or eligibility")
    raw = json.loads(task.recipe_json)["recipe"]
    population = raw["population"]
    if len(population["fit"]["inputs"]) != 128 or "inputs" in population:
        raise ValueError("unexpected retained prediction data or fit geometry")
    if fp32 and any(
        str(x.dtype) != "torch.float32" for x in (task.inputs, task.targets, task.scores)
    ):
        raise ValueError("compact FP32 request lost precision identity")
    return dict(
        status="COMPLETED",
        seconds=seconds,
        fit_rows=128,
        features=512,
        peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
        recipe_sha256=hashlib.sha256(task.recipe_json.encode()).hexdigest(),
        inputs_sha256=hashlib.sha256(memoryview(task.inputs.numpy())).hexdigest(),
        targets_sha256=hashlib.sha256(memoryview(task.targets.contiguous().numpy())).hexdigest(),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("family", choices=("dt", "rf", "extra_trees", "gbdt"))
    parser.add_argument("rows", type=int, choices=(25000, 60000))
    parser.add_argument("--fp32", action="store_true")
    args = parser.parse_args()
    try:
        result = check(args.family, args.rows, fp32=args.fp32)
    except (ValueError, RuntimeError, ArithmeticError) as error:
        print(
            json.dumps(
                dict(**vars(args), status="REFUSED", reason=f"{type(error).__name__}: {error}")
            )
        )
        raise
    print(json.dumps(dict(**vars(args), **result)))
