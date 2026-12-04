"""Emit the final retained candidate, including explicit exhausted outcomes."""

import json
from dataclasses import asdict, replace

import torch

from r0.modules.priors.lib.representatives import encode, record_fingerprint
from r0.modules.priors.lib.tabicl_retry_records import TabICLRetriedSource
from r0.modules.priors.lib.training_features import TrainingFeature
from r0.modules.priors.lib.training_task import TrainingTask


def generate_tabicl_retried_source(
    recipe: TabICLRetriedSource, *, seed: int, task_id: int, device: str = "cpu"
) -> TrainingTask:
    if (
        type(recipe) is not TabICLRetriedSource
        or type(seed) is not int
        or type(task_id) is not int
        or (seed, task_id) != (recipe.episode_seed, recipe.task_id)
    ):
        raise ValueError("retried source requires its retained global identity")
    if device != "cpu":
        raise ValueError("retried source currently supports CPU replay only")
    raw = recipe.validate_custody()
    index = len(recipe.attempts) - 1
    selected = recipe.attempts[index]
    x, y = selected.postprocess.apply(raw.inputs.numpy(), raw.targets.numpy())
    order = torch.tensor(selected.postprocess.row_permutation, dtype=torch.int64)
    schema = ()
    if raw.feature_schema:
        schema = tuple(raw.feature_schema[i] for i in selected.postprocess.selected_columns)
        schema += (TrainingFeature(),) * (x.shape[1] - len(schema))
    config = asdict(recipe)
    record = json.loads(raw.recipe_json)
    record["recipe"] = config
    record["seed"] = seed
    record["task_id"] = task_id
    record["execution"]["implementation"] = recipe.version
    source = record_fingerprint((config, seed, task_id))
    card = {
        "version": recipe.version,
        "family": "tabicl_retried_source",
        "accepted": recipe.accepted,
        "exhausted": recipe.exhausted,
        "selected_attempt": index,
        "attempt_count": len(recipe.attempts),
        "active_features": selected.postprocess.active_features,
        "shape": {
            "rows": recipe.shape.rows,
            "context_rows": recipe.shape.context_rows,
            "features": recipe.shape.features,
            "max_features": recipe.shape.max_features,
        },
        "qualification": (
            "Pinned source retry/postprocessing/filter laws with independently addressed r0 "
            "streams and conservative resource admission; source prefix context/query split; "
            "exhaustion returns the final candidate without marking it accepted; "
            "filter scientific benefit NOT_MEASURED"
        ),
        "selected_raw": json.loads(raw.mechanism_json),
    }
    if recipe.request.context_only:
        card["qualification"] = (
            "r0 context-only retry adaptation: context constant removal and class support; "
            "no query-class matching or label-dependent row repair; optional frozen OOB "
            "uses context rows only; source streams and bounded retry custody retained; "
            "scientific benefit NOT_MEASURED"
        )
    return replace(
        raw,
        source_task_id=source,
        episode_id=record_fingerprint((source, "prefix-split-v1", recipe.shape.context_rows)),
        recipe_json=encode(record),
        mechanism_json=encode(card),
        inputs=torch.tensor(x, dtype=raw.inputs.dtype),
        targets=torch.tensor(y, dtype=raw.targets.dtype),
        scores=raw.scores[order],
        probabilities=None if raw.probabilities is None else raw.probabilities[order],
        context_indices=torch.arange(recipe.shape.context_rows, dtype=torch.int64),
        query_indices=torch.arange(recipe.shape.context_rows, recipe.shape.rows, dtype=torch.int64),
        feature_schema=schema,
    )
