"""Audit the two table-based optimizer clocks from the committed learner journal."""

import math
from statistics import median

from . import budget


def rate(used, goal, steps, peak, *, early_regression=False):
    """Independent check of the short linear warmup and the cosine endpoint."""
    if not 0 < used <= goal or steps < 2:
        raise ValueError("invalid optimizer clock")
    tick = max(1, steps * used / goal)
    # The control rounds warmup to ticks.
    warm = steps / 100 if budget.RISING else max(1, round(steps / 100))
    if early_regression and (not budget.RISING or peak != 0.0008):
        raise ValueError("wrong stage A regression peak")
    if tick <= warm:
        return peak * tick / warm
    phase = (tick - warm) / (steps - warm)
    return 1e-7 + (peak - 1e-7) * math.cos(phase * math.pi / 2) ** 2


def segment(rows, identity, classification, prior):
    params = identity["plan"]
    goal = params["inventory_heads"][0 if classification else 1]
    pending, applied = 0, prior
    damped = 0
    sensitive = budget.RISING and params["stage"] == "A" and not classification
    rates, norms, losses = [], [], []
    for r in rows:
        pending += r["count"]
        if pending != r["window"] or r["stepped"] != (r["grad_norm"] is not None):
            raise ValueError("inconsistent accumulation record")
        losses.append(r["loss"])
        if r["stepped"]:
            applied += pending
            pending = 0
            expected = rate(
                applied,
                goal,
                params["steps"],
                identity["peak"],
                early_regression=sensitive,
            )
            if sensitive:
                norm = r["grad_norm"]
                if not 0 <= norm < math.inf:
                    raise ValueError("invalid regression gradient")
                fraction = applied / goal
                weight = 1.0 if fraction <= 0.10 else max(0, (0.25 - fraction) / 0.15)
                if norm * weight > 0.16:
                    expected *= (0.16 / (norm * weight)) ** 2
                    damped += 1
            if not math.isclose(r["lr"], expected, rel_tol=1e-11, abs_tol=1e-15):
                raise ValueError("learning rate differs from table clock")
            rates.append(r["lr"])
            norms.append(r["grad_norm"])
    if pending or not rates:
        raise ValueError("unfinished accumulation")
    return dict(
        tables=applied - prior,
        applied=applied,
        batches=len(rows),
        steps=len(rates),
        start_lr=rates[0],
        max_lr=max(rates),
        end_lr=rates[-1],
        **(dict(end_norm=norms[-1], damped_steps=damped) if budget.RISING else {}),
        median_loss=median(losses),
        max_loss=max(losses),
        median_norm=median(norms),
        max_norm=max(norms),
        loss_spikes=sum(bool(r.get("loss_spike")) for r in rows),
        gradient_spikes=sum(bool(r.get("gradient_spike")) for r in rows),
    )


def measure(stage, identities, rows, boundaries, offset):
    """A window ends only after both specialists have flushed their accumulations."""
    summaries = []
    position = 0
    applied = {False: 0, True: 0}
    for end in boundaries:
        groups = {False: [], True: []}
        while position < len(rows) and rows[position]["cursor"] <= end:
            r = rows[position]
            groups[r["classification"]].append(r)
            position += 1
        for head, name in ((True, "classification"), (False, "regression")):
            item = segment(groups[head], identities[name], head, applied[head])
            summaries.append(dict(stage=stage, through=end + offset, task=name, **item))
            applied[head] = item["applied"]
        if sum(applied.values()) != end:
            raise ValueError("different stage cursor")
    if len(rows) != position:
        raise ValueError("unused optimizer step")
    return summaries
