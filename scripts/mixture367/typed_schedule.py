"""An offline, fixed-size training draw from newly generated typed synthetic graphs."""

import json
import re

import numpy as np

from . import blend_schedule, training_windows

VERSION = "typed-graph-trial-3"
VERSIONS = (VERSION, *blend_schedule.VERSIONS.values())
CODES = "graph-codes-v1"
MONITORS = {
    "validation": "d9e4a9c1052671f8192d7456084f4b4d781517b9dc73ffc36f78b197627bef17",
    "balanced_validation": "abcfaecf6a20c9f8ef7c331e6a9a91c3c87cd740ad83d3987adf05a7aede4ec3",
}
KEYS = ("identity", "source_sha256", "sha256")
LAST = tuple(10752 + 3 * (4 * width + q) + (width + q) % 3 for width in range(4) for q in range(4))


def observation(spec):
    """Keep the original graph observation as the default in every run."""
    if "observation" not in spec:
        return {}
    if (
        spec["observation"] != CODES
        or spec.get("profile") != "cpu"
        or spec.get("mixture") != VERSION
        or not spec.get("graph_index")
        or "target_policy" in spec
    ):
        raise ValueError("unexpected typed graph observation")
    return {"observation": CODES}


def addresses():
    """Cover 208 complete blocks, then one task per width and fraction cell."""
    return [*range(768, 10752), *LAST]


def monitors(plan):
    """Reuse only the two fixed synthetic validation sets from the matched control."""
    from .mixture_schedule import digest

    if any(digest(plan.get(k)) != v for k, v in MONITORS.items()):
        raise ValueError("unexpected synthetic validation panel")
    return {k: plan[k] for k in MONITORS}


def class_count(slot):
    draw, cell = divmod(slot, 48)
    return (2, 3 + (draw + cell // 3) % 8, 0)[cell % 3]


def class_order(slot):
    """Assign output indices independently of graph values, retries, model seed and row split."""
    if type(slot) is not int or not (768 <= slot < 10752 or slot in LAST) or not class_count(slot):
        raise ValueError("unexpected graph class order slot")
    return np.random.default_rng([36775, slot]).permutation(class_count(slot)).tolist()


def ordered_vocabulary(view, row):
    """Change which logit names each class, keeping the original label on every row."""
    from r0.modules.episodes import CompactPredictorView

    order = row["class_order"]
    if (
        row.get("vocabulary") != "declared"
        or "arm" in row
        or row.get("task_type") != view.task_type
        or type(order) is not list
        or len(order) != len(view.classes)
        or any(type(i) is not int for i in order)
        or order != class_order(row.get("slot"))
    ):
        raise ValueError("unexpected graph class order")
    return CompactPredictorView(
        view.task_type,
        view.features,
        view.values,
        view.tags,
        view.strings,
        view.row_ids,
        view.context_count,
        view.context_targets,
        tuple(view.classes[i] for i in order),
        "declared graph classes in slot order v1",
    )


def check(row, slot, seen):
    cell = slot % 48
    width = (8, 16, 32, 64)[cell // 12]
    task = ("binary", "multiclass", "regression")[cell % 3]
    meta = dict(
        vocabulary="declared",
        task_type=task,
        classes=class_count(slot),
        slot=slot,
        width=width,
        quarters=(cell // 3) % 4,
    )
    if (
        set(row) != {*KEYS, *meta, "seed", "active"}
        or any(type(row[k]) is not type(v) or row[k] != v for k, v in meta.items())
        or type(row["active"]) is not int
        or not 1 <= row["active"] <= width
        or type(row["seed"]) is not int
        or not 0 <= row["seed"] - 604_000_000 - slot * 256 < 128
    ):
        raise ValueError("unexpected graph request or vocabulary")
    check_keys(row, seen)


def check_keys(row, seen):
    for k in KEYS:
        value = row[k]
        if not isinstance(value, str) or not re.fullmatch("[0-9a-f]{64}", value) or value in seen:
            raise ValueError("repeated or invalid graph identity")
        seen.add(value)


def training(rows, index, seed, *, exclude=(), version=VERSION):
    from .mixture_schedule import digest

    if len(rows) != 10000 or digest(rows) != index:
        raise ValueError("different typed training index")
    seen = set(exclude)
    if version == VERSION:
        for slot, row in zip(addresses(), rows, strict=True):
            check(row, slot, seen)
    else:
        blend_schedule.check(rows, version, seen)
    ordered = [{k: row[k] for k in (*KEYS, "vocabulary", "task_type", "slot")} for row in rows]
    for row in ordered:
        if row["task_type"] != "regression":
            row["class_order"] = class_order(row["slot"])
    np.random.default_rng([36743, seed]).shuffle(ordered)
    return training_windows.expand(ordered, seed)


def manifest(root, spec, validation_extension):
    if "context_policy" in spec:
        from . import context_training

        base = context_training.parent_spec(spec)
        original = original_manifest(root, base, validation_extension)
        return context_training.redraw(original, base, spec)
    return original_manifest(root, spec, validation_extension)


def original_manifest(root, spec, validation_extension):
    version = spec.get("mixture")
    required = dict(
        schedule_version=4,
        support_screen="windows-v1",
        task="shared",
        validation_mix="balanced-v1",
        context=768,
        queries=256,
        batch=4,
        steps=10000,
        validation=64,
    )
    if (
        version not in VERSIONS
        or any(spec.get(k) != v for k, v in required.items())
        or spec.get("seed") not in (36701, 36702)
        or not spec.get("graph_index")
        or validation_extension
        or {"context_stage", "target_policy", "data_seed"} & spec.keys()
    ):
        raise ValueError("unexpected typed graph training settings")
    policy = observation(spec)
    held = monitors(json.loads((root / "monitors.json").read_bytes()))
    reserved = {row[k] for rows in held.values() for row in rows for k in KEYS}
    index = spec["graph_index"]
    rows = json.loads((root / "index.json").read_bytes())
    train = training(rows, index, spec["seed"], exclude=reserved, version=version)
    return dict(
        version=version,
        publications=dict(typed=index, **MONITORS),
        training=train,
        test=[],
        **policy,
        **{
            k: spec[k]
            for k in ("context", "queries", "batch", "task", "support_screen", "validation_mix")
        },
        **held,
    )
