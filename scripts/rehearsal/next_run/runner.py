"""Disposable diagnostic worker. It cannot publish a training checkpoint."""

import json
import sys
import time
from contextlib import suppress
from multiprocessing.connection import Connection
from pathlib import Path

import torch
from graph_supply import a100, step_training, transport, variable_gpu

from rehearsal import plan, runtime, worker

from . import curriculum, measure, policy, session


def accelerator(packet, fd, pipe):
    from torch._dynamo import config

    series = curriculum.trial(packet["stage"], packet["mode"])
    case = series.cases[0]
    job = runtime.STORAGE / packet["job"]
    notes = []
    device = a100.setup(lambda note: notes.append(dict(note, profile=plan.PROFILE)))
    run = session.Session(series, device)
    try:
        with (
            transport.Pages(case, fd, series=series) as pages,
            step_training.flash(),
            config.patch(recompile_limit=32),
        ):
            worker.warm(run.windows, case, device, notes, boundary=True)
            pipe.send(("ready", notes))
            variable_gpu.consume(case, pages, pipe, device, run.windows, series=series, session=run)
    finally:
        worst = run.worst.save(job)
        if worst:
            (job / "tail.json").write_text(json.dumps(worst, allow_nan=False))


def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    packet = json.loads(Path(sys.argv[1]).read_bytes())
    stop = packet.pop("stop_at")
    policy.validate(packet)
    if not time.monotonic() < stop <= time.monotonic() + packet["timeout"]:
        raise ValueError("invalid diagnostic deadline")
    if len(sys.argv) > 2:
        with Connection(int(sys.argv[3])) as pipe:
            try:
                accelerator(packet, int(sys.argv[2]), pipe)
            except Exception as exc:
                with suppress(ConnectionError):
                    pipe.send(("failure", f"{type(exc).__name__} {exc}"[:480]))
                raise
        return
    mode = packet["mode"]
    if mode in curriculum.ARMS:
        trial = curriculum.trial(packet["stage"], mode)
        worker.run_live(dict(packet, stop_at=stop), trial, "rehearsal.next_run.runner")
        return
    job = runtime.STORAGE / packet["job"]
    job.mkdir()
    with (job / "observation.jsonl").open("x") as stream:

        def emit(row):
            payload = json.dumps(row, allow_nan=False)
            print("stage=diagnostic " + payload, flush=True)
            print(payload, file=stream, flush=True)

        measure.run(emit, sweep=mode == "sweep")


if __name__ == "__main__":
    main()
