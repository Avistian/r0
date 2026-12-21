"""Run one pre-booked synthetic-only survey or resumable training segment on an A100."""

import json
import shutil
import sys
import time
from pathlib import Path

import torch
from graph_supply import fixed_probe, step_training

from r0.modules import model

from . import compute, continuation, frozen, monitors, screen, stability, stage, train

SOURCE = Path("/packet")
CACHE = Path("/tmp/training")
OUT = Path("/results")


def log(file):
    t0 = time.monotonic()

    def emit(**values):
        file.write(
            json.dumps(dict(elapsed=time.monotonic() - t0, **values), allow_nan=False) + "\n"
        )
        file.flush()
        print(" ".join(f"{key}={value}" for key, value in values.items()), flush=True)

    return emit


def restore(plan):
    recipe = train.Recipe.decode(plan["recipe"])
    if (
        not 0 <= plan["start"] < recipe.steps
        or recipe.extend != plan.get("extend", False)
        or bool(plan["start"]) != bool(plan["resume"])
    ):
        raise ValueError("unapproved training configuration")
    run = train.Run(recipe, "cuda")
    if plan["start"]:
        path = SOURCE / "resume.pt"
        if frozen.sha(path) != plan["resume"]:
            raise ValueError("resume content differs from reservation")
        run.resume(path, plan["start"])
    elif recipe.extend:
        run.start_from(SOURCE / "resume.pt")
    return run


def snapshot(run, emit):
    weights = model.weight_fingerprint(run.net)
    run.save(OUT / "state.pt")
    if run.step == run.recipe.steps // 2:
        torch.save(
            dict(weights=run.net.state_dict(), step=run.step, recipe=run.recipe.record()),
            OUT / "midpoint.pt",
        )
    emit(stage="checkpoint", step=run.step, fingerprint=weights, counts=run.counts)


def segment(plan, emit):
    run = restore(plan)
    recipe = run.recipe
    if recipe.method != "original" and run.step == 0:
        torch.save(
            dict(weights=run.net.state_dict(), step=0, recipe=recipe.record()), OUT / "start.pt"
        )
    emit(
        stage="open",
        arm=recipe.arm,
        seed=recipe.seed,
        step=run.step,
        fingerprint=model.weight_fingerprint(run.net),
        counts=run.counts,
    )
    stream = frozen.Stream(CACHE, recipe.seed, "cuda", extend=recipe.extend)
    if recipe.extend and run.step == 0:
        screen.probe(run, emit)
    emit(stage="compiling", arm=recipe.arm, blocks=run.compile())
    stop_at = plan["stop_at"]
    t0 = screen.start()
    start = run.step
    flops = 0
    totals = {}
    while run.step < recipe.steps:
        batch = stream.batch(run.step + 1)
        trace_step = run.step == min(recipe.steps - 1, plan["start"] + 1)
        values = screen.advance(run, batch, trace_step, emit)
        flops += screen.batch_flops(recipe, batch)
        for key in ("cross_entropy", "pinball"):
            if key in values:
                totals.setdefault(key, []).append(values[key])
        if run.step == plan["start"] + 1:
            emit(stage="first_update", seconds=screen.stop(t0), **values, **screen.memory())

        ending = run.step == recipe.steps or time.monotonic() >= stop_at
        save = ending or run.step % 1000 == 0 or run.step == recipe.steps // 2
        if save or run.step % 100 == 0 or run.step in (2, 10, 25, 50):
            seconds = screen.stop(t0)
            emit(
                stage="training",
                step=run.step,
                updates=run.step - start,
                seconds=seconds,
                mfu=compute.rate(flops, seconds),
                forward_flops=flops,
                tables_s=(run.step - start) * frozen.BATCH / seconds,
                grad_norm=values["grad_norm"],
                lr=values["lr"],
                **screen.memory(),
                **{k: sum(v) / len(v) for k, v in totals.items()},
            )
            if recipe.extend and run.step % fixed_probe.EVERY == 0:
                screen.probe(run, emit)
            if recipe.profile == "medium" and run.step in (1500, recipe.steps // 2):
                metrics = stability.signal(run, stream, SOURCE, emit, confirm=False)
                if run.step == recipe.steps // 2 and metrics["regression"]["spread"] < 0.001:
                    raise ValueError("regression collapsed at midpoint")
            if save:
                snapshot(run, emit)
            if ending:
                if recipe.method != "original" and run.step == recipe.steps:
                    folder = SOURCE if recipe.profile == "medium" else CACHE
                    stability.signal(run, stream, folder, emit, confirm=True)
                return
            t0 = screen.start()
            start = run.step
            flops = 0
            totals = {}


def main():
    plan = json.loads(sys.argv[1])
    gpu = torch.cuda.get_device_name()
    if "A100" not in gpu or torch.cuda.get_device_properties(0).total_memory < 75 * 2**30:
        raise ValueError("unexpected GPU")
    torch.set_num_threads(1)
    with (OUT / "events.jsonl").open("x") as file, step_training.flash(), screen.compilation():
        emit = log(file)
        emit(
            stage="setup",
            gpu=gpu,
            profile=plan["profile"],
            torch=torch.__version__,
            revision=plan["revision"],
            source=plan["source"],
        )
        CACHE.mkdir()
        shutil.copyfile(SOURCE / "cache.json", CACHE / "cache.json")
        extend = plan.get("extend", False)
        meta = frozen.verify(CACHE, extend=extend)
        if meta["data"] != plan["data"]:
            raise ValueError("different rank cache in reservation")
        size = continuation.SIZE if extend else stage.SIZE
        stage.decode(Path("/parts"), CACHE / "ranks.bin", size, meta["data"])
        if plan["profile"] == "medium":
            monitors.verify(SOURCE)
            if plan.get("monitor") != monitors.DATA:
                raise ValueError("unexpected monitor digest")
        emit(stage="verified", digest=meta["data"], monitor=plan.get("monitor"))
        if plan["phase"] == "survey":
            if plan.get("purpose") == "stability":
                stability.pilot(CACHE, emit)
            else:
                screen.survey(
                    plan["profile"], CACHE, emit, plan.get("method", "original"), extend=extend
                )
                if extend:
                    from . import boundaries

                    boundaries.measure(plan["stop_at"], emit)
        elif plan["phase"] == "train":
            try:
                segment(plan, emit)
            except Exception as exc:
                emit(stage="training_failed", reason=type(exc).__name__)
                raise
        else:
            raise ValueError("unknown phase")
        emit(stage="complete")


if __name__ == "__main__":
    main()
