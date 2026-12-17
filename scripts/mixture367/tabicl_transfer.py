"""Evaluate one frozen mixture checkpoint at short and long context or on local development data."""

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import torch

from r0.modules import comparison, model

from . import mixture_schedule, mixture_validation, tabicl_queries, tabicl_specialists
from .evaluate_arena import PANEL
from .similarity_replay import measure
from .tabicl_train import build, sample, training_order


def load_run(
    run: Path, *, step: int | None = None
) -> tuple[model.TabICLv2, dict[str, Any], dict[str, Any]]:
    state = torch.load(run / "checkpoint.pt", map_location="cpu", weights_only=True)
    spec = state["plan"]["spec"]
    plan = json.loads((run / "schedule.json").read_bytes())
    segment = (
        "segment_steps" in spec
        and type(step) is int
        and step == state["step"]
        and 0 < step < spec["steps"]
    )
    if (
        "mixture" not in spec
        or spec["task"] != "shared"
        or (state["step"] != spec["steps"] and not segment)
        or mixture_schedule.digest(plan) != state["plan"]["schedule_sha256"]
        or training_order(plan["training"]) != state["plan"]["train_order"]
        or len(plan["training"]) != spec["batch"] * spec["steps"]
    ):
        raise ValueError("expected a completed shared mixture run with its exact schedule")
    net = tabicl_specialists.load(run, spec)
    digest = model.weight_fingerprint(net)
    original = build(spec, "cpu")
    original.load_state_dict(state["model"])
    if (
        digest != state["fingerprint"]
        or model.weight_fingerprint(original) != digest
        or original.config != net.config
    ):
        raise ValueError("inference weights differ from the final checkpoint")
    metadata = dict(
        fingerprint=digest,
        spec=spec,
        schedule_sha256=state["plan"]["schedule_sha256"],
        extensions=state.get("extensions", []),
    )
    if segment:
        from .reference_resume import verify_segment

        verify_segment(run, spec, step, digest, metadata["schedule_sha256"])
        metadata["step"] = step
    elif step is not None:
        events = [e for e in state["history"] if e["step"] == step]
        if (
            type(step) is not int
            or step != spec.get("snapshot_step")
            or not 0 < step < state["step"]
            or len(events) != 1
            or events[0]["tables"] != step * spec["batch"]
        ):
            raise ValueError("no retained snapshot at this step")
        earlier = tabicl_specialists.load(run / f"step-{step}", spec)
        fingerprint = model.weight_fingerprint(earlier)
        if earlier.config != net.config or events[0].get("snapshot_fingerprint") != fingerprint:
            raise ValueError("snapshot differs from the training record")
        metadata.update(step=step, fingerprint=fingerprint)
        return earlier, plan, metadata
    return net, plan, metadata


@torch.inference_mode()
def paired_context(net, pool, record, short, long, queries):
    a, y = sample(pool, record, short, queries)
    b, z = sample(pool, record, long, queries)
    if (
        a.classes != b.classes
        or a.query_ids != b.query_ids
        or y != z
        or not set(a.row_ids[:short]).issubset(b.row_ids[:long])
        or (a.context_count, b.context_count) != (short, long)
    ):
        raise ValueError("expected nested support and identical scored queries")
    first = net(a)
    second = net(b)
    if first.query_ids != a.query_ids or second.query_ids != b.query_ids:
        raise ValueError("changed query order")
    seed = int(record["source_sha256"][:16], 16)
    shuffled = net(mixture_validation.shuffled(b, seed))
    # Keep one regression scale when comparing the same targets across context lengths.
    ratio = 1 if a.classes else first.target_scale / second.target_scale
    return dict(
        identity=record["identity"],
        arm=record["arm"],
        task=a.task_type,
        short=mixture_validation.metric(first, y) * ratio,
        long=mixture_validation.metric(second, z),
        shuffled=mixture_validation.metric(shuffled, z),
        constant=mixture_validation.constant_error(b, z, second),
    )


def synthetic(net, pool, plan, metadata, skip, count, long):
    spec = metadata["spec"]
    short = spec["context"]
    if not short < long <= 3072:
        raise ValueError("supply a longer validation context through 3072")
    records = mixture_schedule.extra_validation(pool, spec, plan, count, skip=skip)
    rows = []
    for i, record in enumerate(records, 1):
        rows.append(paired_context(net, pool, record, short, long, spec["queries"]))
        if i % 32 == 0 or i == len(records):
            print(f"validation={i}/{len(records)}", flush=True)
    return dict(
        split="validation",
        start=spec["validation"] + skip,
        panel_sha256=mixture_schedule.digest(records),
        short=short,
        long=long,
        rows=rows,
    )


def development(net, tables):
    rows = []
    for descriptor in comparison.arena_panel(PANEL):
        episode = comparison.arena_table(tables, descriptor).episode
        rows.append(
            dict(
                did=descriptor.did,
                task=episode.task_type,
                source_sha256=episode.source_task_id,
                split_sha256=episode.episode_id,
                error=measure(episode, net),
            )
        )
        print(f"development={len(rows)}/48", flush=True)
    if len({r["did"] for r in rows}) != 48 or len(rows) != 48:
        raise ValueError("incomplete local development panel")
    return dict(
        split="development", panel_sha256=hashlib.sha256(PANEL.read_bytes()).hexdigest(), rows=rows
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--step", type=int, help="score a retained intermediate snapshot")
    parser.add_argument("--out", type=Path, required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--pool", type=Path)
    source.add_argument("--tables", type=Path)
    parser.add_argument("--skip-extra", type=int)
    parser.add_argument("--count", type=int)
    parser.add_argument("--long", type=int)
    parser.add_argument(
        "--private-queries", type=Path, help="retain predictions locally for --tables"
    )
    parser.add_argument(
        "--verify", action="store_true", help="recompute scores from retained predictions"
    )
    args = parser.parse_args()
    if args.private_queries and (args.pool or args.private_queries.resolve() == args.out.resolve()):
        parser.error("--private-queries requires --tables and a separate output path")
    if args.verify and not args.private_queries:
        parser.error("--verify requires a prior --private-queries run")
    if not args.verify and args.out.exists():
        parser.error("use a new --out path")
    options = (args.skip_extra, args.count, args.long)
    if args.pool and None in options:
        parser.error("--pool requires --skip-extra, --count and --long")
    if args.tables and any(x is not None for x in options):
        parser.error("development inputs use the fixed local split")
    torch.set_num_threads(1)
    net, plan, metadata = load_run(args.run, step=args.step)
    if args.private_queries:
        saved = json.loads(args.out.read_bytes()) if args.verify else None
        details = tabicl_queries.measure_panel(
            comparison.arena_panel(PANEL),
            args.tables,
            net if not args.verify else None,
            metadata,
            args.private_queries,
            replay=saved["private_sha256"] if args.verify else None,
        )
        result = dict(
            split="development",
            panel_sha256=hashlib.sha256(PANEL.read_bytes()).hexdigest(),
            **details,
        )
        if args.verify:
            if dict(**metadata, **result) != saved:
                raise ValueError("replayed scores disagree with report")
            print("verified all private development predictions", flush=True)
            return
    elif args.pool:
        result = synthetic(net, args.pool, plan, metadata, *options)
    else:
        result = development(net, args.tables)
    with args.out.open("x") as stream:
        json.dump(dict(**metadata, **result), stream, allow_nan=False)


if __name__ == "__main__":
    main()
