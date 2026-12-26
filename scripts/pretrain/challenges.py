"""Local, disposable synthetic challenges. Nothing from this file runs on the learner."""

import numpy as np
import torch
from graph_supply import adaptive, campaign
from graph_supply import plan as graph_plan

from r0.modules.model import TableSchedule


def address(round_id, index, attempt):
    """Use only the unallocated suffix of the 45M run. No training slot can draw here."""
    if not (0 <= round_id < 400 and 0 <= index < 4096 and 0 <= attempt < 128):
        raise ValueError("invalid curriculum challenge address")
    offset = campaign.start(45_000_000)
    # Rotate schema quarters on the first attempt just as the live stride does.
    return offset + (round_id * 4096 + index) * 128 + (attempt + index + round_id) % 128


def measure(example, k, prediction):
    """Evaluate two frozen predictors on synthetic rows that will never enter training."""
    n = len(example.support)
    if k:
        fit = np.eye(k)[example.support]
        truth = np.eye(k)[example.labels]
    else:
        fit = example.support.astype(np.float64)[:, None]
        truth = (example.labels.astype(np.float64)[:, None] - example.location) / example.scale
    if prediction.shape != truth.shape or not np.isfinite(prediction).all():
        raise ValueError("invalid student prediction")
    blind = np.r_[fit, np.repeat(fit[:1], len(truth), axis=0)]
    tree = adaptive._tree(example.values, blind, n)
    base = adaptive._loss(truth, fit.mean(axis=0))
    return tuple(adaptive.skill(adaptive._loss(truth, p), base) for p in (tree, prediction))


@torch.inference_mode()
def predict(net, example, classes):
    schedule = TableSchedule(
        64, 512, recompute=False, packed=True, pooled=True, compact_queries=True
    )
    raw = net.forward_prepared_tables(
        torch.from_numpy(example.values)[None],
        torch.from_numpy(example.support)[None],
        schedule=schedule,
    )[0]
    output = raw[:, :classes].softmax(-1) if classes else raw.mean(-1, keepdim=True)
    return output.double().numpy()


def score(models, example, row):
    k = row["classes"]
    prediction = predict(models[bool(k)], example, k)
    teacher, student = measure(example, k, prediction)
    return dict(student=student, teacher=teacher, descriptors=adaptive.describe(example, row))


def draw(round_id, index, selection, start=0):
    """One held-out graph per challenge, subject to all ordinary generator gates."""
    stage, slot, kind, k, balance, rows, width = selection
    if kind == "equal" or rows > 1024 or width > 96:
        raise ValueError("outside challenge envelope")
    for attempt in range(start, 128):
        seed = address(round_id, index, attempt)
        job = graph_plan.Job(slot, kind, k, rows, seed)
        if balance:
            job = graph_plan.Match(**vars(job), balance=balance, eligible=balance)
        example, row = graph_plan.produce(
            job, width=width, observe=stage == "A", screened=stage == "A"
        )
        if example is not None:
            return example, row, attempt
    return None, None, 128


def challenge(round_id, index, spec, heads, models=None):
    """Make the complete selection before comparing either candidate's test labels."""
    from graph_supply import adaptive_draws

    selection = dict(index=index, role=spec)
    start = 0
    control = None
    for redraw in range(adaptive_draws.MAX_REDRAWS + 1):
        item, row, attempt = draw(round_id, index, spec, start)
        if item is None:
            return dict(selection, outcome="exhausted", attempts=attempt)
        if models is None:
            return dict(
                selection,
                address=row["address"],
                attempts=attempt + 1,
                **score(heads, item, row),
            )
        if control is None:
            control = item, row
        verdict = adaptive_draws.decide(models, adaptive.describe(item, row), redraw)
        if verdict != "redraw":
            before = score(heads, *control)
            return dict(
                selection,
                outcome=verdict,
                address=row["address"],
                original=control[1]["address"],
                attempts=attempt + 1,
                redraws=redraw,
                control=before,
                selected=score(heads, item, row) if redraw else before,
            )
        start = attempt + 1
    raise AssertionError("adaptive draw bound")


def tasks(stage, first, round_id, count):
    """Independent synthetic challenges use the same generator roles and eligible shapes."""
    from graph_supply import adaptive_draws

    from . import plan

    if not 1 <= count <= 4096:
        raise ValueError("outside challenge count")
    layout = plan.select(45_000_000)
    w = layout.at(first)
    if w.stage != stage:
        raise ValueError("unexpected challenge stage")
    case = layout.case(w)
    role = case.role
    bank = [
        (stage, slot, *role(slot), g.rows, g.width)
        for g in case.series()
        if adaptive_draws.eligible(stage, g.rows, g.width)
        for slot in g.slots
        if role(slot)[0] != "equal"
    ]
    if not bank:
        raise ValueError("no eligible challenges")
    rng = np.random.default_rng([911, round_id])
    indices = rng.choice(len(bank), size=count, replace=count > len(bank))
    return [(round_id, i, bank[j]) for i, j in enumerate(indices)]
