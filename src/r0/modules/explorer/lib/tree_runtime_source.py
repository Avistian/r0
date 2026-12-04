"""Named retained runtimes whose public traces preserve original component inputs."""

import json
from dataclasses import asdict
from typing import Any

from r0.modules.priors.lib.functional_causal import FunctionalCausalRecipe
from r0.modules.priors.lib.tabicl_addressed_source import TabICLAddressedSource
from r0.modules.priors.lib.tabicl_fixed_scm import TabICLAddressedSCM
from r0.modules.priors.lib.tabicl_retry_records import TabICLRetriedSource
from r0.modules.priors.lib.tabicl_subgroup_tree import TabICLSubgroupTree
from r0.modules.priors.lib.xgboost_population_graph import XGBoostPopulationGraph


def tree_runtime_source(recipe: Any, raw: dict[str, Any]) -> tuple[dict[str, Any], str]:
    """Use only after full outer-task replay validation.

    Retry component inputs must be bound through the public raw-prefixed trace,
    which applies the retained output-to-source row permutation.
    """
    source = recipe
    prefix = "recipe.retained_runtime"
    if isinstance(source, TabICLRetriedSource):
        index = len(source.attempts) - 1
        source = source.attempts[index].inner
        prefix = f"recipe.attempts[{index}].retained_runtime"
    if isinstance(source, TabICLAddressedSCM):
        source = source.recipe
    elif isinstance(source, TabICLAddressedSource):
        source = source.inner
    if isinstance(source, (TabICLSubgroupTree, XGBoostPopulationGraph)):
        runtime = source.runtime
        if isinstance(runtime, FunctionalCausalRecipe):
            return json.loads(json.dumps(asdict(runtime))), prefix
    return raw, "recipe"


def tree_trace_prefix(task_record: dict[str, Any]) -> str:
    """The validated retry inspector already reorders trace values to output rows."""
    return "raw-" if task_record["recipe"].get("version") == "tabicl-retried-source-r0-v1" else ""


def tree_source_rows(recipe: Any, rows: list[int]) -> dict[str, Any]:
    """Preserve the retained selected attempt and exact output/source row identities."""
    if not isinstance(recipe, TabICLRetriedSource):
        return {}
    attempt = recipe.attempts[-1]
    return {
        "selected_attempt": len(recipe.attempts) - 1,
        "attempt_count": len(recipe.attempts),
        "accepted": recipe.accepted,
        "exhausted": recipe.exhausted,
        "output_rows": rows,
        "raw_rows": [attempt.postprocess.row_permutation[row] for row in rows],
        "selected_columns": list(attempt.postprocess.selected_columns),
        "scope": (
            "retained pre-conversion component inputs, before feature selection and row repair"
        ),
    }
