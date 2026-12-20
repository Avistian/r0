"""Audit preemption at a real input boundary with a small CPU network.

The three retained windows contain all delivered synthetic tables. The last
one is replayed after restoring the previous generation. Repeated inputs
never count towards training throughput or the proposed inventory.
"""

import argparse
import hashlib
import json
import resource
import time
from pathlib import Path

import numpy as np
import torch
from graph_supply import input_replay, learner, relay, stability, transport
from graph_supply import stage_checkpoint as checkpoint

from r0.modules.model import TableSchedule

from . import relay_replay, report


def tensors(path, g, mark):
    with np.load(path, allow_pickle=False) as data:
        raw = transport.Batch(
            data["values"],
            data["support"],
            data["labels"],
            tuple(json.loads(data["records"].tobytes())),
        )
    raw.check(len(g.slots), g.rows, g.width)
    if tuple(r["slot"] for r in raw.records) != g.slots:
        raise ValueError("wrong source slots")
    input_replay.digest(raw, expected=mark)
    return learner.tensors(raw, device=torch.device("cpu"))


def slices(data, *, target):
    """Split only the table axis to bound the CPU autograd working set."""
    count, n, f = data.values.shape
    capacity = max(1, min(100_000 // (n * f), 8192 // n, target))
    for a in range(0, count, capacity):
        index = slice(a, a + capacity)
        batch = learner.Tensors(data.values[index], data.support[index], data.labels[index])
        cells = n * f * len(batch.values)
        schedule = TableSchedule(
            columns=max(1, 100_000 // (n * len(batch.values))),
            rows=max(1, 100_000 // (f + 4)),
            recompute=cells > 100_000,
            packed=True,
            pooled=True,
        )
        yield batch, schedule, a + capacity >= count


def train(root, series, tape, models, index, *, record):
    start = series.ends[index - 1] if index else 0
    order = tape.order[start : series.ends[index]]
    heads = {i: bool(series.cases[index].role(series.groups[i].slots[0])[1]) for i in order}
    last = {h: i for i, h in heads.items()}
    for gid in order:
        g = series.groups[gid]
        key = heads[gid]
        data = tensors(root / f"batch-{gid}.npz", g, tape.expected(gid))
        engine = models[key]
        for j, (batch, schedule, end) in enumerate(slices(data, target=engine.target)):
            row = engine.add(batch, last=end and gid == last[key], schedule=schedule)
            record(dict(segment=index, gid=gid, part=j, **row))
    if any(w.pending for w in models.values()):
        raise ValueError("unfinished optimizer step")


def create(target, steps):
    return {
        k: learner.Window(
            stability.make("A", k, steps=steps, profile="cpu", device=torch.device("cpu")),
            initial=0,
            target=target,
        )
        for k in (True, False)
    }


def run(root, out, *, target=64):
    torch.set_num_threads(1)
    if type(target) is not int or target < 1:
        raise ValueError("invalid accumulation target")
    series = relay.Series(relay_replay.triple())
    events = (root / "events.jsonl").read_bytes()
    receipt = hashlib.sha256(events).hexdigest()
    tape = series.replay(map(json.loads, events.splitlines()))
    first = series.cases[0]
    plans = {
        k: dict(
            stage="A",
            seed=first.seed,
            offset=first.offset,
            steps=10000,
            version=input_replay.VERSION,
            receipt=receipt,
        )
        for k in (True, False)
    }
    out.mkdir(exist_ok=False, parents=True)
    store = out / "checkpoint"
    w = create(target, 10000)
    stats = []
    seen = []
    with (out / "updates.jsonl").open("x") as stream:

        def record(row):
            print(json.dumps(row, allow_nan=False), file=stream, flush=True)
            seen.append(row)

        for i, c in enumerate(series.cases):
            start = time.monotonic()
            seen.clear()
            try:
                train(root, series, tape, w, i, record=record)
            except Exception as e:
                print(json.dumps(dict(window=i, status="halt", reason=str(e))), flush=True)
                raise
            entry = checkpoint.save_pair(store, w, plans)
            if sum(r["count"] for r in seen) != c.count or entry["cursor"] != sum(
                a.count for a in series.cases[: i + 1]
            ):
                raise ValueError("incomplete input window")
            for key, engine in w.items():
                rows = [r for r in seen if r["classification"] is key]
                stats.append(
                    dict(
                        window=i,
                        seed=c.seed,
                        offset=c.offset,
                        head="classification" if key else "regression",
                        profile="cpu",
                        target=target,
                        tables=sum(r["count"] for r in rows),
                        updates=sum(r["stepped"] for r in rows),
                        total_steps=engine.step,
                        loss=sum(r["loss"] * r["count"] for r in rows)
                        / sum(r["count"] for r in rows),
                        max_norm=max(r["grad_norm"] for r in rows if r["stepped"]),
                        warnings=sum(
                            bool(r.get("loss_spike") or r.get("gradient_spike")) for r in rows
                        ),
                    )
                )
            print(
                json.dumps(dict(window=i, seconds=time.monotonic() - start, summary=stats[-2:])),
                flush=True,
            )

    restored = create(target, 10000)
    cursor = checkpoint.resume_pair(store, restored, plans, previous=True)
    if cursor != series.total - series.cases[-1].count:
        raise ValueError("unexpected recovery cursor")
    repeated = []
    train(root, series, tape, restored, len(series.cases) - 1, record=repeated.append)
    if seen != repeated:
        raise ValueError("replayed updates changed")
    for k, engine in w.items():
        other = restored[k]
        if (engine.step, engine.tables, engine.trainer.watch.channels) != (
            other.step,
            other.tables,
            other.trainer.watch.channels,
        ):
            raise ValueError("replayed progress changed")
        for field in ("net", "optimizer"):
            torch.testing.assert_close(
                getattr(engine.trainer, field).state_dict(),
                getattr(other.trainer, field).state_dict(),
                rtol=0,
                atol=0,
            )
    report._write(out, "cpu-windows", stats)
    report._write(
        out,
        "cpu-restart",
        [
            dict(
                events_sha256=receipt,
                updates_sha256=hashlib.sha256((out / "updates.jsonl").read_bytes()).hexdigest(),
                source_tables=series.total,
                cursor=cursor,
                verified_tables=sum(r["count"] for r in repeated),
                verified_updates=sum(r["stepped"] for r in repeated),
                matched_trajectory=True,
                matched_weights=True,
                matched_optimizer=True,
                matched_health=True,
                peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            )
        ],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--target", type=int, default=64)
    a = p.parse_args()
    run(a.root, a.out, target=a.target)
