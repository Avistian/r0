"""Replay per-head alarms using saved losses and pre-clipping norms, without modifying checks."""

import argparse
import json
from pathlib import Path

from graph_supply import stability

from graph_supply_audit import report


def replay(rows, phase, *, start=0):
    watch = stability.Watch()
    losses = {True: 0.0, False: 0.0}
    counts = {True: 0, False: 0}
    history = []
    for r in rows:
        kind = r["section"]
        if kind not in ("update", "warmup", "dispatch"):
            continue
        key = r["classification"]
        losses[key] += r["count"] * r["loss"]
        counts[key] += r["count"]
        if kind == "update" and not r["stepped"]:
            continue
        state = watch.channels["classification" if key else "regression"]
        if kind == "update" and (
            counts[key] != r["window"] or state["count"] + 1 + start != r["optimizer_step"]
        ):
            raise ValueError(f"{phase} clock or weight mismatch")
        norm = r["grad_norm"]
        obj = losses[key] / counts[key]
        step = state["count"] + 1
        data = dict(
            phase=phase,
            head="classification" if key else "regression",
            step=step,
            count=counts[key],
            norm=norm,
            loss=obj,
            ref_norm=state["norm"],
            ref_loss=state["loss"],
            recorded=bool(r.get("loss_spike") or r.get("gradient_spike")),
        )
        try:
            flags = watch.observe(key, loss=obj, norm=norm)
        except stability.Stop:
            history.append(dict(**data, alarm=True, halt=True))
            break
        history.append(dict(**data, alarm=any(flags.values()), halt=False))
        counts[key] = 0
        losses[key] = 0.0
    if not history or (not history[-1]["halt"] and any(counts.values())):
        raise ValueError(f"{phase} incomplete record")
    return history


def build(paths, out):
    summary = []
    changed = []
    for p in paths:
        phase = json.loads((p / "reservation.json").read_text())["phase"]
        gate = phase in ("gate", "feeder")
        rows = {}
        with (p / "measurements.jsonl").open() as stream:
            for r in map(json.loads, stream):
                if gate:
                    if (
                        r["section"] in ("feeder-A", "feeder-B", "feeder-C")
                        and r["event"]["section"] == "update"
                    ):
                        rows.setdefault(phase + "-" + r["section"][-1], []).append(r["event"])
                elif r["section"] in ("update", "warmup", "dispatch"):
                    rows.setdefault(phase, []).append(r)
        if gate and len(rows) != 3:
            raise ValueError("missing stage")
        for label, events in rows.items():
            items = replay(events, label)
            changed.extend(r for r in items if r["recorded"] != r["alarm"] or r["halt"])
            for h in ("classification", "regression"):
                head = [r for r in items if r["head"] == h]
                print(
                    label,
                    h,
                    len(head),
                    sum(r["recorded"] for r in head),
                    sum(r["alarm"] for r in head),
                    any(r["halt"] for r in head),
                    flush=True,
                )
                summary.append(
                    dict(
                        phase=label,
                        head=h,
                        history=len(head),
                        recorded=sum(r["recorded"] for r in head),
                        alarms=sum(r["alarm"] for r in head),
                        halt=any(r["halt"] for r in head),
                    )
                )
    out.mkdir(exist_ok=False, parents=True)
    report._write(out, "guard-history", summary)
    if changed:
        report._write(out, "guard-changes", changed)


def regbatch(i, b, scaled):
    import torch
    from graph_supply import learner

    from .recovery import episode

    x = torch.cat([episode(4 * (i * b // 2 + j) + 3)[0].values for j in range(b // 2)])
    y = x[..., 0] + x[..., 1]
    if scaled:
        s = y[:, :14]
        y = (y - s.mean(1, keepdim=True)) / s.std(1, correction=0, keepdim=True)
    return learner.Tensors(x, y[:, :14], y[:, 14:])


def probe(b, scaled, clock):
    import torch
    from graph_supply import learner

    model = stability.make("A", False, steps=clock, device=torch.device("cpu"), profile="cpu")
    w = learner.Window(model, initial=0, target=b)
    first = []
    trace = []
    limit = 500 if clock == 65536 else 150
    for i in range(limit):
        try:
            v = w.add(regbatch(i, b, scaled), last=True)
            first.append(v["loss"])
            if v.get("loss_spike") or v.get("gradient_spike"):
                trace.append(i + 1)
        except stability.Stop:
            trace.append(i + 1)
            break
    return dict(
        batch=b,
        standardized=scaled,
        planned_steps=clock,
        warmup=max(1, round(0.01 * clock)),
        completed=w.step,
        first=first[0],
        last=first[-1],
        last20=sum(first[-20:]) / len(first[-20:]),
        alarms=trace,
        limit=limit,
        halt=w.step != limit,
    )


def stress(out):
    """Measure an alarm for a deliberately simple task. Never change the guard after a stop."""
    import torch

    torch.set_num_threads(1)
    out.mkdir(exist_ok=False, parents=True)
    records = []
    for b in (2, 8, 32, 128):
        for clock in (150, 10000, 65536):
            for scaled in (True,) if clock == 65536 else (False, True):
                result = probe(b, scaled, clock)
                print(json.dumps(result), flush=True)
                records.append(result)
    report._write(out, "guard-stress", records)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--stress", action="store_true")
    p.add_argument("paths", type=Path, nargs="*")
    a = p.parse_args()
    if bool(a.paths) == a.stress:
        p.error("choose either --stress or the audited A100 paths")
    if a.stress:
        stress(a.out)
    else:
        build(a.paths, a.out)
