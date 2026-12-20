"""Exercise paired validation, recovery and update clocks using synthetic CPU data.

No external data or training costs. This checks control flow on simple tasks.
The held-out scores do not estimate transfer performance.
"""

import hashlib
import json
import sys
from pathlib import Path
from unittest.mock import patch

import torch
from graph_supply import learner, paired_session, stability, stage_checkpoint
from graph_supply_audit import recovery
from height_cost import check, write

PANEL = "control-linear-holdout-1"
STEPS = {True: 300, False: 150}


def data(start, classification):
    batch = recovery.episode(start)[0]
    if classification:
        return batch
    y = batch.values[..., 0] + batch.values[..., 1]
    support = y[:, :14]
    norm = (y - support.mean(1, keepdim=True)) / support.std(1, correction=0, keepdim=True)
    return learner.Tensors(batch.values, norm[:, :14], norm[:, 14:])


def validate(model, step):
    check(not torch.is_grad_enabled() and not model.net.training, "not in evaluation mode")
    losses = [model.objective(data(1_000_000 + i, model.classification)) for i in range(8)]
    return {"exp_negative_loss": float(torch.stack(losses).mean().neg().exp())}


def session(root, stage, restore=False):
    heads = {
        k: learner.Window(
            stability.make(stage, k, steps=steps, profile="cpu", device=torch.device("cpu")),
            initial=0,
            target=3,
        )
        for k, steps in STEPS.items()
    }
    plans = {
        k: dict(stage=stage, version="normalized-linear-pair-v2", seed=791391, offset=0, steps=v)
        for k, v in STEPS.items()
    }
    return paired_session.Session(
        root, heads, plans, validate, panel=PANEL, resume_run=restore, previous=restore
    )


def consume(run, start, stop):
    rows = []
    for i in range(start, stop):
        for j in range(4):
            rows.append(run.add(data(4 * i + j, j != 3), last=j >= 2))
        run.boundary(8 * (i + 1), end=i == stop - 1)
    return rows


def exercise(out, stage):
    root = out / stage
    trial = session(root, stage)
    consume(trial, 0, 75)
    first = stage_checkpoint.latest(root)[1]
    check(first["cursor"] == 600, "wrong split")
    last = consume(trial, 75, 150)
    events = list(map(json.loads, (root / "events.jsonl").read_text().splitlines()))
    measured = [e for e in events if e["section"] == "validation"]
    # Simulate the loss of the latest file in this new throwaway directory.
    # Preserve the intact bytes. A healthy current generation may not be
    # republished over itself at equal progress.
    latest, head = stage_checkpoint.latest(root)
    latest.rename(root / "intact-for-comparison.pt")
    recovered = session(root, stage, restore=True)
    check(recovered.cursor == 600, "wrong restored cursor")
    repeated = consume(recovered, 75, 150)
    _, repaired = stage_checkpoint.latest(root)
    check(repaired["cursor"] == head["cursor"] and repaired["step"] == head["step"], "wrong commit")
    check(stage_checkpoint.latest(root, previous=True)[1] == first, "lost prior generation")
    check(repeated == last and recovered.cursor == 1200, "trajectory mismatch")
    events = list(map(json.loads, (root / "events.jsonl").read_text().splitlines()))
    checks = [e for e in events if e["section"] == "validation" and e["cursor"] > 600]
    check(checks == [r for r in measured if r["cursor"] > 600] * 2, "changed validation or clocks")
    digest = hashlib.sha256(json.dumps(last, sort_keys=True, allow_nan=False).encode()).hexdigest()
    for k in STEPS:
        a, b = trial.windows[k], recovered.windows[k]
        check(
            a.step == b.step == STEPS[k] and a.trainer.reference == b.trainer.reference,
            "failed to restore",
        )
        for field in ("net", "optimizer"):
            torch.testing.assert_close(
                getattr(a.trainer, field).state_dict(),
                getattr(b.trainer, field).state_dict(),
                rtol=0,
                atol=0,
            )
        check(a.trainer.watch.channels == b.trainer.watch.channels, "health mismatch")
        saved = [r for r in measured if r["classification"] == k]
        clock = "class_step" if k else "reg_step"
        check([r[clock] for r in saved] == list(range(0, STEPS[k] + 1, 150)), "missed validation")
        yield dict(
            stage=stage,
            classification=k,
            updates=a.step,
            matched_updates=sum(r["stepped"] for r in repeated if r["classification"] == k),
            tables=a.tables,
            checks=len(saved),
            first=saved[0]["scores"]["exp_negative_loss"],
            last=saved[-1]["scores"]["exp_negative_loss"],
            continuation=digest,
        )


def run(out):
    torch.set_num_threads(1)
    check(stability.VALIDATE_STEPS == 5000, "production interval changed")
    out.mkdir()
    with patch.object(stability, "VALIDATE_STEPS", 150):
        records = []
        for stage in stability.STAGES:
            rows = list(exercise(out, stage))
            records.extend(rows)
            print(rows, flush=True)
    write(out, "guarded-recovery", records)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
