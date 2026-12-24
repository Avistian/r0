"""Generate one assignment per parent request inside a memory-capped CPU process."""

import resource
import signal
from dataclasses import dataclass, replace
from functools import partial

from . import campaign, distances, observation, speculative, uniqueness, variable
from .measure import _memory
from .transport import Pages


@dataclass(frozen=True)
class Task:
    gid: int
    page: int
    size: int
    indices: tuple[int, ...]
    bundle: variable.Group
    segment: int = 0

    def portion(self, start, end=None):
        slots = self.bundle.slots[start:end]
        if not slots:
            raise ValueError("empty task partition")
        return replace(
            self, bundle=replace(self.bundle, slots=slots), indices=self.indices[start:end]
        )


def check_allocation(case, spares=0):
    """Reserve support cores even when every generator runs single-threaded."""
    support = 3 if case.stage == "A" else 4
    if (
        type(case.workers) is not int
        or type(spares) is not int
        or not 0 <= spares <= 4
        or not 1 <= case.workers <= 64 - support - spares
    ):
        raise ValueError("invalid CPU allocation")


def split_enabled(case, make):
    return (
        make is variable.make
        and case.recipe == observation.RECIPE
        and case.offset >= campaign.FIRST
    )


def generate(pipe, case, task, pages, make, *, claimed=False, focus=None):
    accepted = []

    def note(row):
        # Bound one proposal even if a slot needs several pages of refusals.
        # The supervisor still enforces the original whole-trial deadline.
        signal.alarm(case.timeout)
        pipe.send(("attempt", row))
        if row["status"] == "accepted":
            accepted.append(row)

    params = dict(count=case.count, offset=case.offset, emit=note)
    if claimed:
        params["claim"] = partial(uniqueness.request, pipe)
    if make is variable.make:
        if focus is not None:
            params["focus"] = focus
        params["role"] = case.role
        if case.recipe == observation.RECIPE:
            params["observe"] = True
            if hasattr(case, "quality_version"):
                params["screened"] = True
        if split_enabled(case, make):
            params["split"] = True
        params["overflow"] = partial(campaign.request, pipe)
    samples = make(task.bundle, **params)
    if (
        len(samples) < len(task.bundle.slots)
        and params.get("split")
        and accepted[-1]["attempt"] >= campaign.ATTEMPTS
    ):
        task = task.portion(0, len(samples))
    pages.write(task, samples, accepted)
    return records(accepted, samples)


def records(accepted, samples):
    return [
        dict(
            slot=r["slot"],
            classes=r["classes"],
            address=r["address"],
            location=x.location,
            scale=x.scale,
            **({"feature_key": r["feature_key"]} if "feature_key" in r else {}),
            **({"choice": (r["focus"]["outcome"], r["focus"]["redraws"])} if "focus" in r else {}),
        )
        for r, x in zip(accepted, samples, strict=True)
    ]


def run(pipe, series, fd, make, team, worker, claimed=False):
    sources = series.cases
    case = sources[0]
    signal.signal(signal.SIGALRM, signal.SIG_DFL)
    signal.signal(signal.SIGTERM, signal.SIG_DFL)
    with Pages(case, fd, series=series) as pages, distances.helping(team, worker):
        limit = _memory()[0] + (case.memory << 20)
        resource.setrlimit(resource.RLIMIT_AS, (limit, limit))
        while (task := pipe.recv()) is not None:
            request = task.task if isinstance(task, speculative.Probe) else task
            case = sources[request.segment]
            signal.alarm(case.timeout)
            try:
                if isinstance(task, speculative.Probe):
                    record, example = task.execute(case, overflow=partial(campaign.request, pipe))
                    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                    pipe.send(("candidate", (record, example, peak)))
                    del example
                    continue
                focus = series.focus[task.segment] if hasattr(series, "focus") else None
                result = generate(pipe, case, task, pages, make, claimed=claimed, focus=focus)
            except Exception as exc:
                pipe.send(("failure", f"{type(exc).__name__} {exc}"[:480]))
                return
            finally:
                signal.alarm(0)
            pipe.send(("complete", (result, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)))
