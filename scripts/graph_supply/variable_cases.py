"""Worker and page configurations for the variable-shape qualification runs."""

from dataclasses import replace

from . import campaign, observation


def _schedule(stage, cores):
    """Keep A under the report bound. Use the actual first two windows of B and C."""
    from itertools import islice

    from . import curriculum

    if stage == "A":
        windows = (
            curriculum.Window(i, "A", 250_000 + i * 10_000, 10_000, 36763 + i) for i in range(2)
        )
        workers, pages = cores - 3, 96
    else:
        layout = curriculum.Layout((49_057_200, 822_400, 120_400), seed=3670001)
        windows = islice((w for w in layout.windows() if w.stage == stage), 2)
        workers, pages = cores - 4, 48
    return tuple(
        replace(
            w.case(recipe=observation.RECIPE, screened=True, measured=True, balanced=True),
            workers=workers,
            pages=pages,
        )
        for w in windows
    )


def cases(phase):
    from . import gpu_budget
    from .variable_pool import Extended

    if phase in gpu_budget.CHAINS:
        cores = gpu_budget.resources(phase)["cpu"][1]
        if phase in gpu_budget.SCHEDULE:
            return _schedule(phase[-1], cores)
        if phase == "masked":
            # Keep each 10k cycle whole within the 64 MiB receipt limit.
            return tuple(
                Extended(
                    cores - 3,
                    recipe=observation.RECIPE,
                    pages=96,
                    seed=36760 + i,
                    offset=campaign.start(220_000 + i * 10_000),
                )
                for i in range(3)
            )
        a = Extended(cores - 3, recipe="C128", seed=36750, offset=campaign.start(200_000))
        return a, replace(a, count=2000, seed=36751, offset=campaign.start(210_000))
    return (configuration(phase),)


def configuration(phase):
    from .gpu_budget import COMPACT_HOST, LONG, STREAM
    from .variable_pool import Buffered, Case, Extended, Rolling, Tall, WideFirst

    if phase in LONG:
        return Tall(**LONG[phase])

    if phase in STREAM:
        cpu, _, recipe, seed, offset = STREAM[phase]
        if phase in COMPACT_HOST:
            cls = Extended if recipe == "C1024" else WideFirst
            if phase == "ramC":
                cls = Buffered
            return cls(cpu - 3, recipe=recipe, seed=seed, offset=offset, count=40000)
        cfg = Rolling(cpu - 3, recipe=recipe, seed=seed, offset=offset)
        return replace(cfg, count=40000, pages=32) if phase in ("holdC", "holdC2") else cfg
    if phase == "packed24":
        return Case(21, calibrated=True, pages=64)
    return Case(
        {"variable16": 14, "variable24": 22, "variable32": 30, "shared24": 22}[phase],
        shared=phase == "shared24",
    )
