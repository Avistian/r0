"""Synthetic-only check of label dependence and query variation before architecture ranking."""

import math

import numpy as np
import torch

from . import frozen, monitors, train

COUNTS = dict(regression=24, binary=12, multiclass=12)
PILOT_STEPS = 1500
METHODS = ("muon", "scaled")


def sample(meta, steps, *, confirm=False):
    split = steps * frozen.BATCH
    unused = set(range(len(meta["entries"]))) - set(meta["orders"]["36701"][:split])
    for seed in frozen.SCHEDULES:
        order = meta["orders"][str(seed)]
        if unused != set(order[split:]) or unused.intersection(order[:split]):
            raise ValueError("unmatched unused windows")
    if confirm:
        unused.difference_update(sample(meta, steps))
    remaining = COUNTS.copy()
    indices = []
    for index in np.random.default_rng(35851 + int(confirm)).permutation(sorted(unused)):
        task = kind(meta["entries"][index][-1])
        if remaining[task]:
            indices.append(int(index))
            remaining[task] -= 1
        if not any(remaining.values()):
            return indices
    raise ValueError("insufficient unused windows")


def kind(classes):
    return "regression" if not classes else ("binary" if classes == 2 else "multiclass")


def shuffle(labels, index):
    rng = torch.Generator().manual_seed(35851 + index)
    return labels[:, torch.randperm(labels.size(1), generator=rng)]


def passes(metrics, *, profile="small"):
    counts = monitors.COUNTS if profile == "medium" else COUNTS
    if set(metrics) != set(counts):
        return False
    for task, count in counts.items():
        cell = metrics[task]
        margin, spread = (0.05, 0.10) if task == "regression" else (0.005, 0.02)
        if (
            cell["count"] != count
            or not all(0 <= v < math.inf for v in cell.values())
            or min(cell["shuffled"], cell["baseline"]) - cell["error"] < margin
            or cell["spread"] < spread
        ):
            return False
    return True


def select(results):
    if [r["method"] for r in results] != list(METHODS):
        raise ValueError("incomplete or reordered stability pilot")
    for result in results:
        if result["step"] != PILOT_STEPS or result["passed"] != passes(result["metrics"]):
            raise ValueError("unverified stability result")
    return next((r["method"] for r in results if r["passed"]), None)


def measures(actual, shuffled, y, labels, classes):
    if classes:
        truth = torch.nn.functional.one_hot(labels[0], classes)
        constant = torch.nn.functional.one_hot(y[0], classes).double().mean(0)

        def brier(p):
            return float((p - truth).square().sum(1).mean())

        values = actual[:, :classes].softmax(-1)
        return dict(
            error=brier(values),
            shuffled=brier(shuffled[:, :classes].softmax(-1)),
            baseline=brier(constant),
            spread=float((values - values.mean(0)).abs().sum(1).mean() / 2),
        )
    truth = labels[0].double()
    scale = truth.std(correction=0)
    if not scale > 0:
        raise ValueError("constant regression target")

    def rmse(values):
        return float((truth - values).square().mean().sqrt())

    values = actual.mean(1)
    return dict(
        error=rmse(values),
        shuffled=rmse(shuffled.mean(1)),
        baseline=rmse(y.double().mean()),
        spread=float(values.std(correction=0) / scale),
    )


def assess(net, meta, data, *, confirm):
    """Use only the fourth window. Verification also runs independently in CPU FP32."""
    indices = sample(meta, 7500, confirm=confirm)
    if any(index % 4 != 3 for index in indices):
        raise ValueError("expected fourth window")
    return measure(net, meta["entries"], data, indices)


def independent(net, folder, device):
    """Medium training uses the fourth window, so assess only independent monitoring tables."""
    entries = monitors.verify(folder)
    data = frozen.read(folder / "monitor.bin", monitors.DATA, device)
    return measure(net, entries, data, range(len(entries)))


@torch.inference_mode()
def measure(net, entries, data, indices):
    scores = {task: [] for task in COUNTS}
    for index in indices:
        entry = entries[index]
        classes = entry[-1]
        x, y, labels = frozen.unpack(data, entry)
        task = net.classification if classes else net.regression
        schedule = train.schedule(x.size(1))
        with torch.autocast(data.device.type, dtype=torch.bfloat16, enabled=data.is_cuda):
            actual = task.forward_prepared_tables(x, y, schedule=schedule)[0]
            changed = task.forward_prepared_tables(x, shuffle(y, index), schedule=schedule)[0]
        scores[kind(classes)].append(
            measures(actual.double(), changed.double(), y, labels, classes)
        )
    result = {}
    for key, rows in scores.items():
        result[key] = dict(count=len(rows))
        for name in rows[0]:
            reduce = np.median if name == "spread" else np.mean
            result[key][name] = float(reduce([r[name] for r in rows]))
    return result


def signal(run, stream, folder, emit, *, confirm):
    from . import screen

    # Discard compiler wrappers and use the exact trained weights, like the CPU replay.
    recipe = run.recipe
    net = train.networks(recipe).to(run.device).eval()
    net.load_state_dict(run.net.state_dict(), strict=True)
    if recipe.profile == "medium":
        metrics = independent(net, folder, run.device)
        details = dict(monitor=monitors.DATA)
        stage = "confirmation" if confirm else "monitor"
    else:
        metrics = assess(net, frozen.verify(folder), stream.data, confirm=confirm)
        details = {}
        stage = "confirmation" if confirm else "stability"
    emit(
        stage=stage,
        method=recipe.method,
        arm=recipe.arm,
        seed=recipe.seed,
        step=run.step,
        metrics=metrics,
        passed=passes(metrics, profile=recipe.profile),
        **details,
    )
    del net
    screen.release()
    return metrics


def pilot(folder, emit):
    from . import screen

    stream = frozen.Stream(folder, min(frozen.SCHEDULES), "cuda")
    for method in METHODS:
        torch.compiler.reset()
        recipe = train.Recipe("tabicl", stream.seed, "small", train.RETRY_STEPS, method)
        run = train.Run(recipe, "cuda")
        emit(stage="pilot", method=method, recipe=recipe.record(), blocks=run.compile())
        start = screen.start()
        for step in range(1, PILOT_STEPS + 1):
            values = screen.advance(run, stream.batch(step), step == 2, emit)
            if step in (1, 10) or step % 100 == 0:
                emit(
                    stage="pilot_update",
                    method=method,
                    seconds=screen.stop(start),
                    **screen.memory(),
                    **values,
                )
        signal(run, stream, folder, emit, confirm=False)
        del run
        screen.release()
