"""Evaluate the reproducible step-zero state of a fresh r0 model separately from training."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import torch
from mixture367 import mixture_schedule as schedules
from mixture367 import tabicl_panel as panel
from mixture367 import tabicl_queries as queries
from mixture367 import tabicl_train as train
from mixture367.evaluate_arena import PANEL
from mixture367.tabicl_transfer import synthetic

from r0.modules import comparison, model


def reconstruct(run):
    plan = json.loads((run / "schedule.json").read_bytes())
    state = torch.load(run / "checkpoint.pt", map_location="cpu", weights_only=True)
    spec = state["plan"]["spec"]
    event = state["history"][0]
    if (
        state.get("extensions")
        or "initial_fingerprint" in state["plan"]
        or event["step"] != 0
        or event["training_loss"] is not None
        or state["plan"]["schedule_sha256"] != schedules.digest(plan)
        or train.training_order(plan["training"]) != state["plan"]["train_order"]
        or state["plan"]["publication"] != plan["publications"]
    ):
        raise ValueError("the run must have a fresh and fully specified step zero")
    net = train.build(spec, "cpu").eval()
    meta = dict(
        spec=spec,
        fingerprint=model.weight_fingerprint(net),
        step=0,
        schedule_sha256=schedules.digest(plan),
    )
    return net, plan, meta, event


def verify(net, plan, meta, event, pool):
    spec = meta["spec"]

    def read(record):
        return train.sample(pool, record, spec["context"], spec["queries"])

    def same(a, b):
        if isinstance(a, dict):
            return a.keys() == b.keys() and all(same(v, b[k]) for k, v in a.items())
        return math.isclose(a, b, abs_tol=1e-4, rel_tol=1e-4)

    primary = train.evaluate(net, (read(row) for row in plan["validation"]))
    balanced = train.balanced_scores(net, plan["balanced_validation"], read)
    if not same(primary, event["metrics"]) or not same(balanced, event["balanced_validation"]):
        raise ValueError("mismatch with step-zero validation")
    print(
        f"verified step zero on {len(plan['validation']) + balanced['tables']} validation tables",
        flush=True,
    )
    return dict(metrics=primary, balanced_validation=balanced)


def development(net, meta, tables, private):
    data = comparison.arena_panel(PANEL)
    result = queries.measure_panel(data, tables, net, meta, private)
    saved = queries.measure_panel(
        data, tables, None, meta, private, replay=result["private_sha256"]
    )
    if saved != result:
        raise ValueError("changed query evidence")
    return dict(
        split="development", panel_sha256=hashlib.sha256(PANEL.read_bytes()).hexdigest(), **result
    )


def evaluate(run, pool, tables, root, parts):
    net, plan, meta, event = reconstruct(run)

    def store(name, result):
        with (root / f"{name}.json").open("x") as stream:
            json.dump(dict(meta, **result), stream, allow_nan=False)

    if "val" in parts:
        store("validation", verify(net, plan, meta, event, pool))
    if "dev" in parts:
        store("dev", development(net, meta, tables, root / "private.json"))
    if "panel" in parts:
        rows = panel.measure(net)
        store(
            "panel",
            dict(
                version=panel.VERSION,
                panel_sha256=schedules.digest([r["identity"] for r in rows]),
                diagnostic_only=True,
                rows=rows,
                summary=panel.summarize(rows),
            ),
        )
    if "transfer" in parts:
        extended = max(512, meta["spec"]["context"] + 256)
        store("synthetic", synthetic(net, pool, plan, meta, 704, 384, extended))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--pool", type=Path, required=True)
    parser.add_argument("--tables", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--parts",
        nargs="+",
        choices=["val", "dev", "panel", "transfer"],
        default=["val", "dev", "panel", "transfer"],
    )
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    evaluate(args.run, args.pool, args.tables, args.out, args.parts)
