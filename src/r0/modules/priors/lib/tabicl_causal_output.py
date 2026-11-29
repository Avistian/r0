"""Strict replay decoding and transport for latent-cause TabICL tasks."""

import json
from dataclasses import asdict, fields, replace
from typing import Any

import torch

from r0.modules.priors.lib.causal_limits import CausalLimits
from r0.modules.priors.lib.fitted_tree_decoding import fitted_array, fitted_object
from r0.modules.priors.lib.function_metadata import admit_function_metadata
from r0.modules.priors.lib.functional_causal_evaluation import generate_functional_causal
from r0.modules.priors.lib.generator_snapshot import GeneratorSnapshot
from r0.modules.priors.lib.linear import LinearRecipe
from r0.modules.priors.lib.raw_draw_records import RawDrawLimits
from r0.modules.priors.lib.representatives import encode, record_fingerprint
from r0.modules.priors.lib.sampled_graph_decoding import construction_matches
from r0.modules.priors.lib.tabicl_causal_mlp import (
    CAUSAL_STREAMS,
    TabICLCausalMLP,
    realize_causal_mlp,
)
from r0.modules.priors.lib.tabicl_conversion_options import TabICLConversionOptions
from r0.modules.priors.lib.tabicl_group_decoding import tabicl_subgroup_from_dict
from r0.modules.priors.lib.training_features import TrainingFeature
from r0.modules.priors.lib.training_task import TrainingTask

_DEFAULT = CausalLimits()


def tabicl_causal_mlp_from_dict(
    data: dict[str, Any],
    *,
    limits: CausalLimits = _DEFAULT,
) -> TabICLCausalMLP:
    """Reconstruct from admitted controls/streams, then compare every retained field."""
    admit_function_metadata(data, limits)
    try:
        values = fitted_object(data, TabICLCausalMLP)
        subgroup = tabicl_subgroup_from_dict(values["subgroup"], limits=limits)
        carrier = fitted_object(values["carrier"], LinearRecipe)
        carrier["class_offsets"] = fitted_array(carrier.get("class_offsets", ()), 100)
        task = LinearRecipe(**carrier)
        options = fitted_object(values["options"], TabICLConversionOptions)
        declared = CausalLimits(**fitted_object(options["limits"], CausalLimits))
        if any(getattr(declared, f.name) > getattr(limits, f.name) for f in fields(limits)):
            raise ValueError("causal MLP declared limits exceed caller limits")
        options["limits"] = declared
        options["raw_limits"] = RawDrawLimits(**fitted_object(options["raw_limits"], RawDrawLimits))
        request = TabICLConversionOptions(**options)
        if any(
            type(values[n]) is not int or not 0 <= values[n] < 2**63 for n in ("seed", "task_id")
        ):
            raise ValueError("invalid causal table identity")
        states = tuple(
            GeneratorSnapshot(**fitted_object(s, GeneratorSnapshot))
            for s in fitted_array(values["initial"], len(CAUSAL_STREAMS))
        )
        if len(states) != len(CAUSAL_STREAMS):
            raise ValueError("causal MLP requires every construction stream")
        streams = {
            n: s.restore(byte_limit=request.raw_limits.state_bytes)
            for n, s in zip(CAUSAL_STREAMS, states, strict=True)
        }
        realization = realize_causal_mlp(
            subgroup, task, request, values["seed"], values["task_id"], streams
        )
        from r0.modules.priors.lib.generator_snapshot import snapshot_generator

        final = tuple(snapshot_generator(streams[n]) for n in CAUSAL_STREAMS)
        result = TabICLCausalMLP(
            subgroup, task, request, values["seed"], values["task_id"], states, final, realization
        )
        if not construction_matches(result, data):
            raise ValueError("causal MLP archive differs from complete replay")
        return result
    except (
        KeyError,
        TypeError,
        AttributeError,
        OverflowError,
        RecursionError,
        IndexError,
    ) as error:
        raise ValueError("malformed causal MLP archive") from error


def generate_tabicl_causal_mlp(
    recipe: TabICLCausalMLP,
    *,
    seed: int,
    task_id: int,
    device: str = "cpu",
) -> TrainingTask:
    if any(type(v) is not int for v in (seed, task_id)) or (seed, task_id) != (
        recipe.seed,
        recipe.task_id,
    ):
        raise ValueError("causal MLP requires its retained table identity")
    recipe.validate_custody()
    realization = recipe.realization
    original = generate_functional_causal(
        realization.base,
        seed=seed,
        task_id=task_id,
        device=device,
        root_populations=recipe.context(),
    )
    config = asdict(recipe)
    record = json.loads(original.recipe_json)
    record["recipe"] = config
    record["execution"]["implementation"] = recipe.version
    conversion = realization.conversion
    k = conversion.options.classes
    card = {
        "version": recipe.version,
        "family": "tabicl_causal_mlp",
        "group_id": recipe.subgroup.group.group_id,
        "subgroup_id": recipe.subgroup.subgroup_id,
        "root_normalization": asdict(realization.batch),
        "readout": asdict(realization.readout),
        "target_feature_overlap": realization.readout.overlap,
        "requested_classes": k,
        "occupied_classes": sorted(set(conversion.targets)) if k else [],
        "qualification": (
            "TabICL 9530bd6 causal geometry; NumPy streams; "
            "finite float64 tables; no split repair or retries"
        ),
        "runtime": json.loads(original.mechanism_json),
    }
    source = record_fingerprint((config, seed, task_id))
    return replace(
        original,
        source_task_id=source,
        episode_id=record_fingerprint((source, recipe.task.split, recipe.task.context_rows)),
        task_type=recipe.task.task_type,
        classes=tuple(str(i) for i in range(k)),
        recipe_json=encode(record),
        mechanism_json=encode(card),
        inputs=torch.tensor(conversion.features, dtype=torch.float64, device=device),
        targets=torch.tensor(
            conversion.targets, dtype=torch.int64 if k else torch.float64, device=device
        ),
        probabilities=None,
        feature_schema=(TrainingFeature(),) * recipe.task.features,
        target_origin="native-variable-v1",
    )
