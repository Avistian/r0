"""Pre-update numerical alarms and stage-specific promotion checks."""

import math
from dataclasses import dataclass

from . import learner, step_training

STAGES = {"A": (4096, 1e-3, 10.0), "B": (25000, 1.25e-4, 10.0), "C": (60000, 2.5e-5, 1.0)}
CHECKPOINT_S = 1800
VALIDATE_STEPS = 5000


class Stop(RuntimeError):
    """Stop the stage without consuming the offending batch or launching retries."""


def make(stage, classification, *, steps, device, profile="paper"):
    _, peak, clip = STAGES[stage]
    model = learner.Training(classification, device=device, profile=profile, optimizer="adamw")
    model.optimizer = step_training.FusedAdamW(model.net, steps=steps, peak=peak)
    model.watch = Watch()
    model.clip = clip
    model.stage = stage
    return model


class Watch:
    """Independent 100-step moving baselines for CE and pinball.

    An isolated hard task is recorded, never silently skipped. A burst of
    three of the last five stops before the next optimizer mutation. The
    ratios are engineering defaults for investigation, not fitted bounds.
    """

    def __init__(self):
        self.halted = False
        self.channels = {
            k: dict(loss=None, norm=None, count=0, flags=[])
            for k in ("classification", "regression")
        }

    def observe(self, classification, *, loss, norm):
        if self.halted:
            raise Stop("stage halted")
        if type(classification) is not bool or not (0 <= loss < math.inf and 0 <= norm < math.inf):
            self.halted = True
            raise Stop("invalid loss or gradient")
        key = "classification" if classification else "regression"
        state = self.channels[key]
        active = state["count"] >= 20
        alert = dict(
            loss_spike=active and loss > 2 * max(state["loss"], 1e-8),
            gradient_spike=active and norm > 5 * max(state["norm"], 1e-8),
        )
        spike = any(alert.values())
        state["flags"] = (state["flags"] + [spike])[-5:]
        state["count"] += 1
        if sum(state["flags"]) >= 3:
            self.halted = True
            raise Stop(
                f"repeated {key} loss or gradient spikes step={state['count']} "
                f"loss={loss:.9g} loss_limit={2 * max(state['loss'], 1e-8):.9g} "
                f"norm={norm:.9g} norm_limit={5 * max(state['norm'], 1e-8):.9g}"
            )
        if not spike:
            for field, value in (("loss", loss), ("norm", norm)):
                old = state[field]
                # Calibrate with the mean of the entire unguarded prefix.
                # Starting a 100-step EMA at the first tiny batch would still
                # give it 68% of the weight when the alarms become active.
                weight = 2 / 101 if active else 1 / state["count"]
                state[field] = value if old is None else old + (value - old) * weight
        return alert


@dataclass(frozen=True)
class Evidence:
    wait: float
    compute_mfu: float
    peak_gib: float
    short_wait: float
    resume_ok: bool
    cost: float
    remaining: float
    parity: bool
    baseline: dict
    current: dict
    long_gain: float


def performance(*, wait, short_wait, compute_mfu, peak_gib, metered=False):
    """Apply the same clock, throughput and peak limits at every stop."""
    if not (
        0 <= compute_mfu <= 1
        and 0 <= wait <= 1
        and 0 <= short_wait <= 1
        and 0 < peak_gib < math.inf
    ):
        raise ValueError("invalid stage evidence")
    failures = []
    if peak_gib > 72:
        failures.append("peak")
    if max(wait, short_wait) >= 0.05:
        failures.append("learner_wait")
    if compute_mfu < 0.3 and not (metered and compute_mfu > 0):
        failures.append("compute_mfu")
    return failures


def blockers(stage, e, *, metered=False):
    if (
        stage not in STAGES
        or not 0 < e.cost < math.inf
        or not 0 <= e.remaining < math.inf
        or not math.isfinite(e.long_gain)
        or type(e.resume_ok) is not bool
        or type(e.parity) is not bool
    ):
        raise ValueError("invalid stage evidence")
    failures = performance(
        wait=e.wait,
        short_wait=e.short_wait,
        compute_mfu=e.compute_mfu,
        peak_gib=e.peak_gib,
        metered=metered and e.remaining <= 1500,
    )
    for reason, ok in (
        ("restart", e.resume_ok),
        ("parity", e.parity),
        ("budget", e.cost <= e.remaining),
    ):
        if not ok:
            failures.append(reason)
    if stage != "A":
        required = {"classification", "regression"}
        if not required <= e.baseline.keys() or e.baseline.keys() != e.current.keys():
            raise ValueError("invalid retention evidence")
        for family, baseline in e.baseline.items():
            score = e.current[family]
            if not math.isfinite(baseline) or not math.isfinite(score):
                raise ValueError("invalid retention score")
            if score < baseline - 0.02:
                failures.append(family + "_retention")
        if stage == "C" and e.long_gain < 0.01:
            failures.append("long_gain")
    return failures
