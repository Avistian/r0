"""Allow only disposable probes of the medium model on a fixed, bounded inventory."""

import json
import re

from rehearsal import budget

from . import curriculum, measure, packing, schedule, targets

KIND = "short-check-v1"
MODES = ("qualify", "sweep", *curriculum.ARMS)


def spec(mode):
    if mode not in MODES:
        raise ValueError("unsupported diagnostic")
    live = mode in curriculum.ARMS
    cores = 64 if live else 8
    timeout = 800 if live else 850 if mode == "sweep" else 600
    if budget.maximum(cores, timeout) >= 2:
        raise ValueError("diagnostic would exceed the per-check ceiling")
    trial = curriculum.trial("A", mode) if live else None
    return dict(
        kind=KIND,
        mode=mode,
        cores=cores,
        timeout=timeout,
        tables=trial.total if live else 0,
        stage="A" if live else "resident",
        source="rehearsal-range" if live else "synthetic-tensors",
        count_toward_pretraining=False,
        inventory=trial.inventory if live else curriculum.digest(measure.SHAPES),
        order=trial.order if live else None,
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
