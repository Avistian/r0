"""Named retained runtimes whose public traces preserve original component inputs."""

import json
from dataclasses import asdict
from typing import Any

from r0.modules.priors.lib.functional_causal import FunctionalCausalRecipe
from r0.modules.priors.lib.tabicl_addressed_source import TabICLAddressedSource
from r0.modules.priors.lib.tabicl_fixed_scm import TabICLAddressedSCM
from r0.modules.priors.lib.tabicl_subgroup_tree import TabICLSubgroupTree
from r0.modules.priors.lib.xgboost_population_graph import XGBoostPopulationGraph


def tree_runtime_source(recipe: Any, raw: dict[str, Any]) -> tuple[dict[str, Any], str]:
    """Use only after full outer-task replay validation; no retry-wrapper unwrapping.

    These public source inspectors emit runtime root-N/causal-N values in original
    row order. Retry wrappers instead prefix and permute rows and are excluded.
    """
    source = recipe
    if isinstance(source, TabICLAddressedSCM):
        source = source.recipe
    elif isinstance(source, TabICLAddressedSource):
        source = source.inner
    if isinstance(source, (TabICLSubgroupTree, XGBoostPopulationGraph)):
        runtime = source.runtime
        if isinstance(runtime, FunctionalCausalRecipe):
            return json.loads(json.dumps(asdict(runtime))), "recipe.retained_runtime"
    return raw, "recipe"
