"""Generate one assignment per parent request inside a memory-capped CPU process."""

import resource
import signal
from functools import partial

from . import campaign, distances, observation, speculative, variable
from .measure import _memory
from .transport import Pages


def split_enabled(case, make):
    return (
        make is variable.make
        and case.recipe == observation.RECIPE
        and case.offset >= campaign.FIRST
    )


def generate(pipe, case, task, pages, make):
    accepted = []

    def note(row):
        # Bound one proposal even if a slot needs several pages of refusals.
        # The supervisor still enforces the original whole-trial deadline.
        signal.alarm(case.timeout)
        pipe.send(("attempt", row))
        if row["status"] == "accepted":
            accepted.append(row)

    params = dict(count=case.count, offset=case.offset, emit=note)
    if make is variable.make:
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
        )
        for r, x in zip(accepted, samples, strict=True)
    ]


def run(pipe, sources, fd, make, team, worker):
    case = sources[0]
    signal.signal(signal.SIGALRM, signal.SIG_DFL)
    signal.signal(signal.SIGTERM, signal.SIG_DFL)
    with Pages(case, fd) as pages, distances.helping(team, worker):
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
                result = generate(pipe, case, task, pages, make)
            except Exception as exc:
                pipe.send(("failure", f"{type(exc).__name__} {exc}"[:480]))
                return
            finally:
                signal.alarm(0)
            pipe.send(("complete", (result, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)))
