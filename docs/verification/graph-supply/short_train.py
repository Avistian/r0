"""Resume two small CPU learners in the middle of a 12-window diagnostic.

The 12 input windows have shortened lengths. Reuse the production training
loop's boundaries, validation callback, preparation receipts and checkpoints.
Only the operator clock is synthetic. No elapsed time is used for pricing.
"""

import argparse
import hashlib
import json
from dataclasses import replace
from pathlib import Path

import torch
from check_pair import PANEL, validate
from graph_supply import (
    curriculum,
    input_replay,
    learner,
    paired_session,
    stability,
    stage_checkpoint,
)
from graph_supply_audit import cpu_follow
from height_cost import check, write
from short_chain import COUNT, SIZE, SPLIT, checked

TARGET = 64


def stream(folder, series, tape, begin=0, stop=COUNT):
    for i in range(begin, stop):
        gids = tape.order[series.ends[i - 1] if i else 0 : series.ends[i]]
        heads = {g: bool(series.cases[i].role(series.groups[g].slots[0])[1]) for g in gids}
        last = {v: k for k, v in heads.items()}
        for gid in gids:
            group = series.groups[gid]
            data = cpu_follow.tensors(folder / f"batch-{gid}.npz", group, tape.expected(gid))
            key = heads[gid]
            check(key == data.classification, "wrong task")
            for batch, schedule, end in cpu_follow.slices(data, target=TARGET):
                yield i, batch, schedule, end and gid == last[key], end and gid == gids[-1]


def clocks(path, series, tape):
    targets = {True: 0, False: 0}
    pending = {k: 0 for k in targets}
    for _, batch, _, last, edge in stream(path, series, tape):
        key = batch.classification
        pending[key] += len(batch.values)
        if pending[key] >= TARGET or last:
            targets[key] += 1
            pending[key] = 0
        if edge:
            check(not any(pending.values()), "unflushed planner")
    return targets


def session(root, series, steps, receipt, now, *, resume=False):
    first = series.cases[0]
    inventory = []
    for i, case in enumerate(series.cases):
        w = curriculum.Window(i, "A", i * SIZE, SIZE, 3670001 + i)
        mark = w.identity(
            case.series(), recipe="C128M6", screened=True, measured=True, balanced=True
        )
        inventory.append(
            dict(stage="A", index=i, first=w.first, tables=w.count, seed=w.seed, shape_sha256=mark)
        )
    models = {
        k: learner.Window(
            stability.make("A", k, steps=v, profile="cpu", device=torch.device("cpu")),
            initial=0,
            target=TARGET,
        )
        for k, v in steps.items()
    }
    plans = {
        k: dict(
            stage="A",
            version=input_replay.VERSION,
            seed=first.seed,
            offset=first.offset,
            steps=v,
            receipt=receipt,
        )
        for k, v in steps.items()
    }
    return paired_session.Session(
        root,
        models,
        plans,
        validate,
        panel=PANEL,
        inventory=inventory,
        resume_run=resume,
        previous=resume,
        clock=lambda: now[0],
    )


def consume(run, windows, now, first):
    rows = []
    for i, batch, schedule, last, edge in windows:
        r = run.add(batch, last=last, schedule=schedule)
        rows.append(r)
        if edge:
            done = first + i + 1
            if done == SPLIT:
                now[0] += stability.CHECKPOINT_S
            run.boundary(done * SIZE, end=done == COUNT)
            print(
                f"stage=training boundary={done} cursor={run.cursor}"
                f" cls={run.windows[True].step} reg={run.windows[False].step}",
                flush=True,
            )
    return rows


def exercise(path, out, *, table_limits=False):
    torch.set_num_threads(1)
    torch.manual_seed(3670001)
    series, _, tape = checked(path)
    steps = clocks(path, series, tape)
    limits = steps
    if table_limits:
        # A 200-table window has 132 classifier and 68 regressor slots.
        # Compare an independent bound against the code used by the trainer.
        limits = {k: COUNT * ((n + TARGET - 1) // TARGET) for k, n in ((True, 132), (False, 68))}
    receipt = hashlib.sha256((path / "events.jsonl").read_bytes()).hexdigest()
    now = [0.0]
    original = session(out, series, limits, receipt, now)
    original.verify_series(series)
    start = consume(original, stream(path, series, tape, stop=SPLIT), now, 0)
    _, middle = stage_checkpoint.latest(out)
    check(middle["cursor"] == SPLIT * SIZE, "missed timer save")
    final = consume(original, stream(path, series, tape, begin=SPLIT), now, 0)
    latest, head = stage_checkpoint.latest(out)
    check(head["cursor"] == COUNT * SIZE, "missed final save")
    latest.rename(out / "intact-final.pt")
    recovered = session(out, series, limits, receipt, now, resume=True)
    check(recovered.cursor == SPLIT * SIZE, "restored wrong prefix")
    folder = path / "regenerated"
    from graph_supply import relay
    from short_chain import events

    sub = relay.Series([replace(c, workers=1) for c in series.cases[SPLIT:]])
    recovered.verify_series(sub)
    second = sub.replay(events(folder))
    for orig, repeat in zip(tape.windows[SPLIT:], second.windows, strict=True):
        check(
            orig.order == repeat.order
            and orig.grants == repeat.grants
            and all(orig.expected(k) == repeat.expected(k) for k in orig.order),
            "resumed input changed",
        )
    repeated = consume(recovered, stream(folder, sub, second, stop=COUNT - SPLIT), now, SPLIT)
    check(final == repeated, "trajectory mismatch")
    _, repair = stage_checkpoint.latest(out)
    check(repair["cursor"] == head["cursor"] and repair["step"] == head["step"], "wrong commit")
    check(stage_checkpoint.latest(out, previous=True)[1] == middle, "lost previous")
    digest = hashlib.sha256(
        json.dumps(repeated, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()
    log = [json.loads(line) for line in (out / "events.jsonl").read_bytes().splitlines()]
    results = []
    for k, target in steps.items():
        a, b = original.windows[k], recovered.windows[k]
        check(
            a.step == b.step == target
            and a.tables == b.tables
            and a.trainer.reference == b.trainer.reference
            and a.trainer.watch.channels == b.trainer.watch.channels,
            "head mismatch",
        )
        for field in ("net", "optimizer"):
            torch.testing.assert_close(
                getattr(a.trainer, field).state_dict(),
                getattr(b.trainer, field).state_dict(),
                rtol=0,
                atol=0,
            )
        scores = [e for e in log if e["section"] == "validation" and e["classification"] == k]
        clock = "class_step" if k else "reg_step"
        check(
            [e[clock] for e in scores] == [0, target, target] and scores[1] == scores[2],
            "validation mismatch",
        )
        results.append(
            dict(
                stage="A",
                classification=k,
                tables=a.tables,
                steps=target,
                restart_tables=sum(r["count"] for r in final if r["classification"] == k),
                restart_steps=sum(r["stepped"] for r in final if r["classification"] == k),
                warnings=sum(
                    bool(r.get("gradient_spike") or r.get("loss_spike"))
                    for r in start + final
                    if r["classification"] == k
                ),
                receipt=receipt,
                trajectory=digest,
                weights_equal=True,
                optimizer_equal=True,
                health_equal=True,
                validation_equal=True,
            )
        )
    if table_limits:
        import math

        from graph_supply import event_journal

        state = torch.load(stage_checkpoint.latest(out)[0], map_location="cpu", weights_only=True)
        event_journal.verify(out, state["journal"])
        for row in results:
            k = row["classification"]
            w = recovered.windows[k]
            opt = w.trainer.optimizer
            lr = opt.param_groups[0]["lr"]
            check(
                math.isclose(lr, 0.1 * opt.peak)
                and w.trainer.validated_tables == w.tables == recovered.inventory.goal(k)
                and limits[k] == recovered.inventory.max_steps(k, TARGET)
                and limits[k] > w.step,
                "incomplete table schedule",
            )
            row.update(
                limit=limits[k],
                final_lr=lr,
                validated_tables=w.trainer.validated_tables,
                journal_verified=True,
            )
    write(out, "table-restart" if table_limits else "twelve-restart", results)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--table-limits", action="store_true")
    exercise(**vars(p.parse_args()))
