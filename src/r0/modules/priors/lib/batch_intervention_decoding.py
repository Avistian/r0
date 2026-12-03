"""Metadata-only matched intervention admission precedes original fitting replay."""

from dataclasses import fields
from typing import Any

from r0.modules.priors.lib.batch_graph_task import (
    batch_graph_recipe_from_dict,
    preflight_batch_generation,
)
from r0.modules.priors.lib.batch_intervention_records import BatchGraphIntervention
from r0.modules.priors.lib.causal_intervention_records import HardIntervention, SoftIntervention
from r0.modules.priors.lib.causal_limits import CausalLimits
from r0.modules.priors.lib.converted_decoding import categorical_converter_from_dict
from r0.modules.priors.lib.frozen_function_decoding import frozen_function_from_dict
from r0.modules.priors.lib.frozen_function_evaluation import function_geometry
from r0.modules.priors.lib.functional_causal_decoding import functional_array, functional_record
from r0.modules.priors.lib.node_pipeline import pipeline_from_dict
from r0.modules.priors.lib.observation_envelope_admission import observation_metadata_cost
from r0.modules.priors.lib.typed_batch_task import typed_batch_recipe_from_dict


def admit_batch_intervention(data: Any, *, limits: CausalLimits):
    observation_metadata_cost(data, limits)
    try:
        raw = functional_record(data, BatchGraphIntervention)
        if raw["version"] != "matched-batch-graph-intervention-v1" or raw["mode"] != "matched":
            raise ValueError("batch interventions support only matched retained populations")
        source = raw["source"]
        typed = source["version"] == "actual-typed-batch-graph-recipe-v1"
        if source["version"] not in (
            "actual-batch-graph-recipe-v1",
            "actual-typed-batch-graph-recipe-v1",
        ):
            raise ValueError(
                "batch intervention requires an original numerical or typed first pass"
            )
        preflight_batch_generation(source, seed=source["seed"], task_id=source["task_id"])
        batch = source["batch"]
        declared = CausalLimits(**functional_record(batch["request"]["limits"], CausalLimits))
        cap = CausalLimits(
            **{
                f.name: min(getattr(limits, f.name), getattr(declared, f.name))
                for f in fields(CausalLimits)
            }
        )
        plans = batch["plan"]["mechanisms"]["nodes"] if typed else batch["plan"]["nodes"]
        widths = tuple(n["width"] for n in plans)
        rows = batch["request"]["rows"] if typed else batch["request"]["task"]["rows"]
        targets = {
            a[0]
            for a in (batch["plan"]["layout"]["spans"][1] if typed else batch["request"]["target"])
        }
        if (
            type(rows) is not int
            or not 1 <= rows <= 20000
            or not 1 <= len(widths) <= cap.nodes
            or any(type(w) is not int or not 1 <= w <= cap.node_channels for w in widths)
            or sum(widths) > cap.total_channels
        ):
            raise ValueError("batch intervention exceeds bounded source geometry")
        numbers, storage = observation_metadata_cost(data, cap)
        working = 128 * rows * sum(widths)
        if (
            4 * numbers + 8 * rows * sum(widths) > cap.parameters
            or 4 * storage + working > cap.working_bytes
        ):
            raise ValueError("batch intervention aggregate source/population budget exceeded")
        for i, (plan, node) in enumerate(zip(plans, batch["nodes"], strict=True)):
            parents = functional_array(plan["parents"])
            if any(type(p) is not int or not 0 <= p < i for p in parents) or len(
                set(parents)
            ) != len(parents):
                raise ValueError("batch source has invalid parent addresses")
            pipeline = pipeline_from_dict(node["pipeline"])
            working += 16 * rows * pipeline.working_extra_channels
            if parents:
                function = frozen_function_from_dict(node["mechanism"]["function"], limits=cap)
                _, work, _ = function_geometry(function)
                working += 16 * rows * work
        if typed:
            for category in batch["categories"]:
                converter = categorical_converter_from_dict(
                    category["fitted"]["converter"], limits=cap
                )
                working += 16 * rows * len(converter.vocabulary) * (converter.width + 8)
                if converter.post_function is not None:
                    _, work, _ = function_geometry(converter.post_function)
                    working += 16 * rows * work
        if 4 * storage + working > cap.working_bytes:
            raise ValueError("batch intervention original evaluation budget exceeded")
        changes: list[HardIntervention | SoftIntervention] = []
        occupied: set[tuple[int, str, int]] = set()
        soft: set[int] = set()
        for item in functional_array(raw["interventions"]):
            if item["version"] == "hard-causal-intervention-v1":
                change = functional_record(item, HardIntervention)
                for name in ("channels", "values"):
                    change[name] = functional_array(change[name])
                current = HardIntervention(**change)
                if current.category is not None:
                    raise ValueError("batch categorical clamps require a separate converter policy")
            elif item["version"] == "soft-causal-intervention-v1":
                change = functional_record(item, SoftIntervention)
                if change["function"] is None or any(
                    change[k] is not None for k in ("noise_scale", "noise_response", "exogenous")
                ):
                    raise ValueError(
                        "batch soft changes require only an exported descendant function"
                    )
                change["function"] = frozen_function_from_dict(change["function"], limits=cap)
                current = SoftIntervention(**change)
            else:
                raise ValueError("unsupported batch intervention record")
            i = current.node
            if not 0 <= i < len(widths) or i in targets:
                raise ValueError("batch policies cannot replace target nodes or invalid addresses")
            if isinstance(current, SoftIntervention):
                function = current.function
                assert function is not None
                parents = plans[i]["parents"]
                if (
                    not parents
                    or function.input_width != sum(widths[p] for p in parents)
                    or function.output_width != widths[i]
                ):
                    raise ValueError("batch soft function requires matching descendant geometry")
                if i in soft or any(node == i for node, _, _ in occupied):
                    raise ValueError("overlapping batch interventions")
                soft.add(i)
                _, work, _ = function_geometry(function)
                working += 16 * rows * work
            else:
                if any(c >= widths[i] for c in current.channels) or i in soft:
                    raise ValueError("invalid or overlapping batch channels")
                if typed and any(
                    c["node"] == i
                    and any(
                        c["fitted"]["converter"]["start"]
                        <= channel
                        < c["fitted"]["converter"]["stop"]
                        for channel in current.channels
                    )
                    for c in batch["categories"]
                ):
                    raise ValueError(
                        "batch categorical channels require a separate converter clamp"
                    )
                locations = (
                    ("state", "readout")
                    if current.location == "state_and_readout"
                    else (current.location,)
                )
                keys = {(i, location, c) for location in locations for c in current.channels}
                if occupied & keys:
                    raise ValueError("overlapping batch interventions")
                occupied.update(keys)
            changes.append(current)
        if not changes:
            raise ValueError("batch intervention requires an explicit change")
        if 4 * storage + working > cap.working_bytes:
            raise ValueError("batch intervention function working budget exceeded")
        return raw, tuple(changes), cap
    except (KeyError, TypeError, AttributeError, IndexError, OverflowError) as error:
        raise ValueError("malformed matched batch intervention") from error


def batch_intervention_from_dict(data: Any, *, limits: CausalLimits):
    raw, changes, cap = admit_batch_intervention(data, limits=limits)
    decode = (
        typed_batch_recipe_from_dict
        if raw["source"]["version"] == "actual-typed-batch-graph-recipe-v1"
        else batch_graph_recipe_from_dict
    )
    return BatchGraphIntervention(decode(raw["source"], limits=cap), changes)
