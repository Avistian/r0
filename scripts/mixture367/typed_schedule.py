"""An offline, fixed-size training draw from newly generated typed synthetic graphs."""

import json
import re

import numpy as np

from . import training_windows

VERSION = "typed-graph-trial-3"
CODES = "graph-codes-v1"
MONITORS = {
    "validation": "d9e4a9c1052671f8192d7456084f4b4d781517b9dc73ffc36f78b197627bef17",
    "balanced_validation": "abcfaecf6a20c9f8ef7c331e6a9a91c3c87cd740ad83d3987adf05a7aede4ec3",
}
KEYS = ("identity", "source_sha256", "sha256")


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
    last = [10752 + 3 * (4 * width + q) + (width + q) % 3 for width in range(4) for q in range(4)]
    return list(range(768, 10752)) + last


def monitors(plan):
    """Reuse only the two fixed synthetic validation sets from the matched control."""
    from .mixture_schedule import digest

    if any(digest(plan.get(k)) != v for k, v in MONITORS.items()):
        raise ValueError("unexpected synthetic validation panel")
    return {k: plan[k] for k in MONITORS}


def check(row, slot, seen):
    draw, cell = divmod(slot, 48)
    width = (8, 16, 32, 64)[cell // 12]
    task = ("binary", "multiclass", "regression")[cell % 3]
    classes = (2, 3 + (draw + cell // 3) % 8, 0)[cell % 3]
    meta = dict(
        vocabulary="declared",
        task_type=task,
        classes=classes,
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
    for k in KEYS:
        value = row[k]
        if not isinstance(value, str) or not re.fullmatch("[0-9a-f]{64}", value) or value in seen:
            raise ValueError("repeated or invalid graph identity")
        seen.add(value)


def training(rows, index, seed, *, exclude=()):
    from .mixture_schedule import digest

    if len(rows) != 10000 or digest(rows) != index:
        raise ValueError("different typed training index")
    seen = set(exclude)
    for slot, row in zip(addresses(), rows, strict=True):
        check(row, slot, seen)
    ordered = [{k: row[k] for k in (*KEYS, "vocabulary", "task_type", "slot")} for row in rows]
    np.random.default_rng([36743, seed]).shuffle(ordered)
    return training_windows.expand(ordered, seed)


def manifest(root, spec, validation_extension):
    required = dict(
        mixture=VERSION,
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
        any(spec.get(k) != v for k, v in required.items())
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
    train = training(rows, index, spec["seed"], exclude=reserved)
    return dict(
        version=VERSION,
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
