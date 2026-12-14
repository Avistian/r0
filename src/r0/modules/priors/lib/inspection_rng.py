"""Recover the target generation stream from a saved recipe."""

from typing import Any

import numpy as np

from r0.modules.priors.lib import row_chunks
from r0.modules.priors.lib.causal import causal_rng
from r0.modules.priors.lib.functional_causal_evaluation import functional_rng
from r0.modules.priors.lib.representatives import record_fingerprint


def inspection_rng(record: dict[str, Any], stream: str) -> np.random.Generator:
    recipe = record["recipe"]
    if recipe["version"] in (
        "functional-causal-v1",
        "standalone-network-innovations-v1",
        "network-observation-recipe-v1",
        "sampled-hyperprior-graph-v1",
        "sampled-joint-hyperprior-graph-v1",
        "fitted-functional-causal-v1",
        "xgboost-fitted-functional-causal-v1",
        "sampled-xgboost-functional-causal-v1",
        "sampled-fitted-functional-causal-v1",
        "population-fitted-functional-causal-v1",
        "sampled-population-fitted-functional-causal-v1",
        "support-population-functional-causal-v1",
        "functional-causal-v2",
        "sampled-functional-graph-v1",
        "sampled-parent-graph-v1",
        "sampled-topology-graph-v1",
        "sampled-geometry-graph-v1",
    ):
        return functional_rng(record["seed"], record["task_id"], stream)
    if recipe["version"] in ("causal-v1", "causal-v2"):
        return causal_rng(record["seed"], record["task_id"], stream)
    namespace: tuple[object, ...] = (row_chunks.seed_version(recipe),)
    if recipe["version"] in ("fourier-v1", "smooth-v1"):
        namespace += (recipe["family"],)
    if recipe["version"] == "smooth-v1":
        namespace += (recipe["projection"],)
    identity = (*namespace, record["seed"], record["task_id"], (stream,))
    return np.random.default_rng(int(record_fingerprint(identity), 16))
