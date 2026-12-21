"""Allow only disposable probes of the medium model on a fixed, bounded inventory."""

import json
import re
from dataclasses import replace

from rehearsal import budget

from . import curriculum, measure, packing, schedule, targets

KIND = "short-check-v1"
# One fiftieth of the proposed 1M inventory. Select representative shapes
# using only size and work statistics, before issuing any generator request.
SPLIT = {
    "split-a": ("A", 18000, 3688077, 720),
    "split-b": ("B", 1400, 3688217, 470),
    "split-c": ("C", 600, 3688473, 545),
}
LIVE = (*curriculum.ARMS, *SPLIT)
MODES = ("qualify", "sweep", *LIVE)


def trial(mode):
    if mode in SPLIT:
        stage, count, seed, _timeout = SPLIT[mode]
        source = curriculum.trial(stage, "current").cases[0]
        return curriculum.Trial(replace(source, count=count, seed=seed))
    if mode in curriculum.ARMS:
        return curriculum.trial("A", mode)
    raise ValueError("not a live check")


def spec(mode):
    if mode not in MODES:
        raise ValueError("unsupported diagnostic")
    live = mode in LIVE
    cores = 64 if live else 8
    timeout = 800 if live else 850 if mode == "sweep" else 600
    if mode in SPLIT:
        timeout = SPLIT[mode][-1]
    if budget.maximum(cores, timeout) >= 2:
        raise ValueError("diagnostic would exceed the per-check ceiling")
    sample = trial(mode) if live else None
    return dict(
        kind=KIND,
        mode=mode,
        cores=cores,
        timeout=timeout,
        tables=sample.total if live else 0,
        stage=sample.cases[0].stage if live else "resident",
        source="rehearsal-range" if live else "synthetic-tensors",
        count_toward_pretraining=False,
        inventory=sample.inventory if live else curriculum.digest(measure.SHAPES),
        order=sample.order if live else None,
        versions=[curriculum.VERSION, packing.VERSION, schedule.VERSION, targets.VERSION],
    )


def validate(packet):
    supplements = ("job", "revision", "archive", "control")
    if (
        packet.get("mode") not in MODES
        or not all(isinstance(packet.get(k), str) for k in supplements)
        or not re.fullmatch("check-" + packet["mode"] + "-[0-9]{2}", packet["job"])
        or not re.fullmatch("[a-f0-9]{40}", packet["revision"])
        or not all(re.fullmatch("[a-f0-9]{64}", packet[k]) for k in ("archive", "control"))
    ):
        raise ValueError("invalid diagnostic identity")
    observed = {k: v for k, v in packet.items() if k not in supplements}
    if json.dumps(observed, sort_keys=True) != json.dumps(spec(packet["mode"]), sort_keys=True):
        raise ValueError("invalid diagnostic specification")
