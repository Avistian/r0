"""Frozen #367 inventory plans and context-only selection for the 4,096-row pilot."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

from r0.modules.generation import TrainingMixture
from r0.modules.generation.lib import split_requests as sr
from r0.modules.generation.lib.split_ranking import LIBRARY_SHA256

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "mixture366"))
import screen
import upstream
from robust_control import SOURCE

ARMS = ("native", "history", "revised-split", "nine-wide", "equal-weight")
SPLIT = ("revised-split", "nine-wide")
RANKED = ("history", *SPLIT)
ROWS, CONTEXT, ROUTING = 4096, 3072, 2048
CONTROL = TrainingMixture("control", rows=ROWS, context=CONTEXT)
CONTROL_FP32 = TrainingMixture("control-fp32", rows=ROWS, context=CONTEXT)
FP32_VERSION = "pilot-367-fp32-v2"
INCUMBENT = SOURCE / "incumbent.json"
PIN = "e3c7475b0d519344395254b7fcee072d226f6e72f60ea6282a837f63ff857201"
POLICY = {"history": (48, 15, 12, 24, 0, 5), **dict.fromkeys(SPLIT, (9, 3, 3, 6, 264, 2, 4))}


def recipe(arm, *, fp32=False):
    if fp32 and arm == "revised-split":
        raise ValueError("revised-split is excluded from FP32 preparation")
    control = CONTROL_FP32 if fp32 else CONTROL
    if arm not in ARMS:
        raise ValueError("unrecognized pilot arm")
    config = dict(
        version=FP32_VERSION if fp32 else "pilot-367-v1",
        arm=arm,
        rows=ROWS,
        context=CONTEXT,
        max_features=512,
        seed=366,
        core=control.identity if arm == "equal-weight" else upstream.ARCHIVE,
    )
    if arm in RANKED:
        config.update(
            library=LIBRARY_SHA256,
            routing=ROUTING,
            policy=POLICY[arm],
            base=PIN if arm == "history" else sr.RECIPE,
        )
    return hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()


def request(i, width, family, shape="ordinary", setting=0):
    return dict(
        address=i,
        width=width,
        family=family,
        shape=shape,
        setting=setting,
        task="classification" if i % 3 else "regression",
    )


def history(block, start):
    if hashlib.sha256(INCUMBENT.read_bytes()).hexdigest() != PIN:
        raise ValueError("changed historical weights")
    ordinary = sorted(
        r for offset in (2400, 6000) for r in screen.schedule(INCUMBENT, start + offset - 6000)
    )
    removed = set(np.random.default_rng([37203, block]).permutation(200)[:20])
    for n, (i, f, k) in enumerate(ordinary):
        if n // 12 not in removed:
            yield request(i, sr.WIDTHS[i % 4], f, setting=k)
    for i, f, k in sorted(screen.schedule(INCUMBENT, start - 6000))[:120]:
        yield request(i, sr.WIDE_WIDTHS[i % 4], f, "wide", k)
    for slot in range(120):
        i = start + 120 + slot
        mode = ("narrow", "masked", "tail", "masked", "tail")[slot // 3 % 5]
        family = sr.FAMILIES[1 + (slot // 3 + slot % 3) % 6]
        yield request(i, sr.WIDTHS[i % 4], family, mode)


def plan(arm, block):
    # #366 used blocks through 85, plus another address band beginning at 12M.
    if type(block) is not int or block < 86:
        raise ValueError("reserved source block")
    start = 3600000 + 7200 * (block - 64)
    if start + 7200 > 12000000:
        raise ValueError("block overlaps reserved banks")
    if arm in SPLIT:
        return [request(r.address, r.width, r.family, r.shape) for r in sr.requests(block)]
    if arm == "history":
        return list(history(block, start))
    if arm == "native":
        return [
            request(i, sr.WIDTHS[i % 4], "graph-augmented")
            for i in range(start + 1200, start + 2400)
        ]
    if arm == "equal-weight":
        return [
            request(i, sr.WIDTHS[i % 4], CONTROL.proposal(i).family)
            for i in range(block * 1152, (block + 1) * 1152)
        ]
    raise ValueError("unrecognized pilot arm")


def signal(row, x, y, *, fp32=False):
    from r0.modules.generation.lib.split_inventory import _signal

    return _signal((row["address"], (x, y)), train=ROUTING, context=CONTEXT, fp32=fp32)[1]


def route(arm, block, rows):
    from r0.modules.generation.lib.split_inventory import _route

    if arm in SPLIT:
        scores = {r["address"]: r["signal"] for r in rows if r["shape"] == "ordinary"}
        mapping = _route(scores, sr.requests(block)[1152:])
        for r in rows:
            r["family"], r["operation"] = mapping[r["address"]]
            if r["shape"] == "wide" and r["task"] == "classification" and r["active"] > 64:
                r["requested_classes"] = 2
    if arm == "history":
        from wide_classes import schedule

        wide = [r for r in rows if r["shape"] == "wide"]
        classes = schedule(wide)
        for r in wide:
            r["requested_classes"] = classes.get(r["address"])


def render(arm, row, x, y, *, fp32=False):
    identity = recipe(arm, fp32=fp32)
    if fp32:
        from pilot_response import response as curved
        from pilot_response import shaped

        if x.dtype != np.float32 or y.dtype != (np.int64 if row["address"] % 3 else np.float32):
            raise ValueError("pilot response requires FP32 features and regression targets")
    else:
        from robust_draws import curved

        from r0.modules.generation.lib.split_inventory import _shaped as shaped

    from r0.modules.generation.lib.mixture_table import observe

    i, f, shape = row["address"], row["family"], row["shape"]
    if arm == "native":
        row["operation"] = "native"
    elif arm == "history" and shape == "ordinary":
        if fp32:
            from pilot_response import history as transform

            x, y, row["operation"] = transform(x, y, row, CONTEXT)
        else:
            from breadth_confirm import transform as legacy

            settings = (10, 5, 0) if i % 3 else (200, 5, 25)
            x, y, row["operation"] = legacy(
                x, y, i, f, row["setting"], settings, row.get("signal"), context=CONTEXT
            )
    else:
        if shape not in ("wide", "ordinary"):
            x = shaped(x, i, shape, context=CONTEXT)
            row["operation"] = shape
        if shape == "wide":
            row["operation"] = "native" if f == "graph-augmented" and i % 3 == 0 else "curved"
        if row["operation"] != "native":
            y = curved(x, y, i, f, classes=row.get("requested_classes"), context=CONTEXT)
    return observe(
        x=x,
        y=y,
        probabilities=None,
        context=CONTEXT,
        categories=(),
        seed=366,
        index=i,
        classification=bool(i % 3),
        class_count=10,
        transform="unchanged",
        temperature=None,
        identity=identity,
        fp32=fp32,
    )


def reference(arm, path, hashes, *, fp32=False):
    from r0.modules.generation.lib.split_ranking import _library, _panels, verify_split_sources

    # History has twice the split proposal budget. Check uniqueness across both halves.
    if len(set(hashes)) != len(hashes):
        raise ValueError("duplicate source within inventory")
    for start in range(0, len(hashes), 1200):
        verify_split_sources(path, hashes[start : start + 1200])
    raw = _library(path)
    count = 8 if arm == "history" else 56
    return {
        task: [
            panel.astype(np.float32) if fp32 else panel
            for panel in list(_panels(raw, task == "classification"))[:count]
        ]
        for task in ("classification", "regression")
    }


def select(arm, rows, panels, *, fp32=False):
    tasks = ("classification", "regression")
    if any(
        not any(r["accepted"] and r["task"] == task and r["shape"] == "ordinary" for r in rows)
        for task in tasks
    ):
        raise ValueError("shortage of accepted proposals for one or both tasks")
    if arm not in RANKED:
        return {r["address"] for r in rows if r["accepted"]}

    data = tuple(
        [r for r in rows if test(r["shape"])]
        for test in (
            lambda s: s == "ordinary",
            lambda s: s == "wide",
            lambda s: s not in ("ordinary", "wide"),
        )
    )
    policy = POLICY[arm]
    if fp32:
        from pilot_rank import select as rank

        if arm == "revised-split":
            raise ValueError("revised-split is excluded from FP32 preparation")
        selection = rank(arm, data, panels, policy)
    else:
        from historical_confirm import delivery
        from paired_shapes import revised

        if arm == "revised-split":
            result = revised(data, panels, policy)
        else:
            nine = arm == "nine-wide"
            result = delivery(data, panels, policy, small=nine, shifted=nine, focus=nine)
        selection = {r["address"] for r in result.get("primary", [])}
    if len(selection) != 1008:
        raise ValueError("shortage of eligible proposals for frozen quotas")
    return selection
