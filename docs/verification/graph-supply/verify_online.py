"""Exercise learner-side admission and recovery on every table of the 12-window diagnostic.

The offline tape substitutes for the producer connection. The learner receives the complete
prepared group, just as on the GPU. Use a checkpointed loss over slices for CPU memory.
None of these repeated rows count towards speed, the campaign or stage promotion.
"""

import argparse
import hashlib
import json
import resource
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from check_pair import PANEL, validate
from graph_supply import (
    curriculum,
    learner,
    paired_session,
    pinned,
    relay,
    stability,
    stage_checkpoint,
    transport,
)
from graph_supply_audit import cpu_follow
from height_cost import check, write
from short_chain import COUNT, SIZE, SPLIT, checked, events
from torch.utils.checkpoint import checkpoint as recalculate

TARGET = 64


def inventory(series):
    for i, c in enumerate(series.cases):
        w = curriculum.Window(i, "A", i * SIZE, SIZE, 3670001 + i)
        mark = w.identity(c.series(), recipe="C128M6", screened=True, measured=True, balanced=True)
        yield dict(
            index=i, stage="A", first=w.first, tables=w.count, seed=w.seed, shape_sha256=mark
        )


def create(root, series, now, rows, resume):
    device = torch.device("cpu")
    first = series.cases[0]
    models = {}
    plans = {}
    for head, per in ((True, 132), (False, 68)):
        steps = COUNT * ((per + TARGET - 1) // TARGET)
        t = stability.make("A", head, steps=steps, profile="cpu", device=device)
        models[head] = learner.Window(t, initial=0, target=TARGET)
        plans[head] = dict(
            stage="A", steps=steps, version="online-short-v1", seed=first.seed, offset=first.offset
        )
    return paired_session.Session(
        root,
        models,
        plans,
        validate,
        panel=PANEL,
        inventory=rows,
        partial=True,
        resume_run=resume,
        previous=resume,
        clock=lambda: now[0],
    )


def prepare(path, series, tape):
    loader = pinned.Copy(torch.device("cpu"))
    ledgers = series.ledgers(None, tape.grants, strict=True)
    for position, gid in enumerate(tape.order):
        i = series.index(position)
        g = series.groups[gid]
        message = dict(gid=gid, expected_sha256=tape.expected(gid), **ledgers[i].receipt(g.slots))
        with np.load(path / f"batch-{gid}.npz", allow_pickle=False) as data:
            page = transport.Batch(
                data["values"],
                data["support"],
                data["labels"],
                tuple(json.loads(data["records"].tobytes())),
            )
        yield i, pinned.Prepared(loader, page, message)


def bounded_loss(previous):
    def score(data):
        terms = []
        for part, schedule, _ in cpu_follow.slices(data, target=TARGET):
            loss = recalculate(previous, part, schedule=schedule, use_reentrant=False)
            terms.append(loss * (len(part.values) / len(data.values)))
        return torch.stack(terms).sum()

    return score


def run(session, folder, series, tape, clock, start):
    session.verify_series(series, replay=tape)
    for w in session.windows.values():
        w.trainer.objective = bounded_loss(w.trainer.objective)
    last = {}
    for gid in tape.order:
        i = series.index(gid)
        case = series.cases[i]
        last[i, bool(case.role(series.groups[gid].slots[0])[1])] = gid
    rows = []
    for j, (index, source) in enumerate(prepare(folder, series, tape), 1):
        final = last[index, source.batch.classification] == source.gid
        row = session.add(source.batch, last=final, source=source)
        rows.append(row)
        if j == series.ends[index]:
            end = start + index + 1
            if end == SPLIT:
                clock[0] += stability.CHECKPOINT_S
            session.boundary(end * SIZE, end=end == COUNT)
            print(
                "window",
                end,
                "tables",
                session.cursor,
                "peak_kib",
                resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                flush=True,
            )
    return rows


def exercise(path, out):
    torch.manual_seed(3670001)
    torch.set_num_threads(1)
    clock = [0.0]
    series, _, tape = checked(path)
    rows = list(inventory(series))
    first = create(out, series, clock, rows, False)
    initial = run(first, path, series, tape, clock, 0)
    head, saved = stage_checkpoint.latest(out)
    check(saved["cursor"] == SIZE * COUNT, "incomplete first traversal")
    head.rename(out / "intact-final.pt")
    second = create(out, series, clock, rows, True)
    check(second.cursor == SIZE * SPLIT, "incorrect middle restore")
    later = relay.Series([replace(c, workers=1) for c in series.cases[SPLIT:]])
    folder = path / "regenerated"
    repeat = later.replay(events(folder))
    replayed = run(second, folder, later, repeat, clock, SPLIT)
    trained = stage_checkpoint.replay_inputs(out, series, inventory=rows)
    check(
        tape.order == trained.order
        # Concurrent windows can interleave allocations. Each window has its own ledger.
        and all(a.grants == b.grants for a, b in zip(tape.windows, trained.windows, strict=True))
        and all(tape.expected(g) == trained.expected(g) for g in tape.order),
        "journal mismatch",
    )
    check(initial[series.ends[SPLIT - 1] :] == replayed, "trajectory mismatch")
    result = []
    log = list(map(json.loads, (out / "events.jsonl").read_text().splitlines()))
    mark = hashlib.sha256(
        json.dumps(replayed, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()
    for head in (True, False):
        a, b = first.windows[head], second.windows[head]
        check(
            a.tables == b.tables == second.inventory.goal(head) == b.trainer.validated_tables
            and a.step == b.step
            and a.trainer.watch.channels == b.trainer.watch.channels
            and a.trainer.reference == b.trainer.reference,
            "health or progress mismatch",
        )
        for field in ("net", "optimizer"):
            torch.testing.assert_close(
                getattr(a.trainer, field).state_dict(),
                getattr(b.trainer, field).state_dict(),
                rtol=0,
                atol=0,
            )
        vals = [
            row["scores"]
            for row in log
            if row["section"] == "validation" and row["classification"] == head
        ]
        check(len(vals) == 3 and vals[1] == vals[2], "final validation mismatch")
        result.append(
            dict(
                classification=head,
                tables=a.tables,
                updates=a.step,
                replayed=sum(r["count"] for r in replayed if r["classification"] == head),
                replayed_updates=sum(r["stepped"] for r in replayed if r["classification"] == head),
                prepared_groups=len(tape.order),
                grants=len(tape.grants),
                journal_equal=True,
                optimizer_equal=True,
                model_equal=True,
                validation_equal=True,
                trajectory=mark,
            )
        )
    write(out, "online-restart", result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", type=Path)
    p.add_argument("out", type=Path)
    exercise(**vars(p.parse_args()))
