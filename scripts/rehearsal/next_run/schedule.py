"""One warmup and cosine per specialist and stage, keyed by applied table count."""

import math
from bisect import bisect_right

from graph_supply import learner, stability

from rehearsal import plan

from .clock import (
    CLIP,
    FLOOR,
    PEAK,
    REGRESSION_NORM,
    RISING_VERSION,
    TARGET,
    VERSION,
)


def rate(stage, completed, total):
    """The same phase for k of n updates and 64k of 64n tables."""
    if (
        stage not in PEAK
        or type(total) is not int
        or total < 1
        or type(completed) not in (int, float)
        or not 0 <= completed <= total
    ):
        raise ValueError("invalid specialist clock")
    t = completed / total
    peak, warm = PEAK[stage], 0.01
    if t <= warm:
        return peak * (t / warm)
    remaining = (1 + math.cos(math.pi * (t - warm) / (1 - warm))) / 2
    return FLOOR + (peak - FLOOR) * remaining


class Optimizer(plan.Muon):
    identity = VERSION

    def __init__(self, net, stage, budget, *, rising=False, classification=True):
        self.stage = stage
        self.early_regression = rising and stage == "A" and not classification
        if rising:
            self.identity = RISING_VERSION
        super().__init__(net, PEAK[stage], budget)

    def rates(self, step):
        return {"muon": rate(self.stage, step, self.steps)}


def damping(tick, steps, norm):
    """Damp Muon displacements, which are largely insensitive to gradient scale.

    Use the pre-clip norm, independent of the alarm and its moving baseline.
    Relax the constraint continuously between 10% and 25% of A regression.
    """
    if not (0 < tick <= steps and 0 <= norm < math.inf):
        raise ValueError("invalid regression step")
    pressure = norm * min(1.0, max(0.0, (0.25 - tick / steps) / 0.15))
    return (REGRESSION_NORM / max(REGRESSION_NORM, pressure)) ** 2


class Window(learner.Window):
    def prepare_step(self, tick, norm):
        super().prepare_step(tick, norm)
        opt = self.trainer.optimizer
        if opt.early_regression:
            factor = damping(tick, opt.steps, norm)
            for group in opt.param_groups:
                group["lr"] *= factor

    def add(self, batch, *, last, table_goal=None, **options):
        expected = self.trainer.optimizer.steps
        if table_goal != expected or self.tables + self.pending + len(batch.values) > expected:
            raise ValueError("inconsistent specialist clock")
        row = super().add(batch, last=last, table_goal=expected, **options)
        guard = getattr(self, "score_guard", None)
        if guard is not None and row["stepped"]:
            receipt = guard.apply()
            row["qk_guard"] = receipt
            if self.step % 250 == 0 or not getattr(self, "_reported_guard", False):
                print(
                    f"stage=attention head={'class' if self.trainer.classification else 'reg'}"
                    f" specialist_step={self.step}"
                    f" sampled_max={max(receipt['maximum']):.4g}"
                    f" heads_clipped={receipt['clipped']} grad_norm={row['grad_norm']:.5g}",
                    flush=True,
                )
                self._reported_guard = True
        return row


class InventoryWindow(Window):
    """Keep the last few tables in the preceding update, within the same checkpoint."""

    def __init__(self, trainer, ends):
        super().__init__(trainer, initial=0, target=TARGET)
        self.ends = ends
        trainer.optimizer.identity += "-merge-tail-v1"

    def step_due(self, count, last):
        index = bisect_right(self.ends, self.tables)
        if count <= 0 or index == len(self.ends):
            raise ValueError("outside specialist inventory")
        remaining = self.ends[index] - self.tables - self.pending - count
        if remaining < 0 or last is not (remaining == 0):
            raise ValueError("inconsistent specialist boundary")
        return last or (self.pending + count >= self.target and remaining >= self.target)


def create(
    stage,
    classification,
    budget,
    *,
    device,
    profile="medium",
    parent=None,
    rising=False,
    inventory=None,
):
    """Start a new measurement, or transfer weights at a reviewed stage change.

    A new optimizer owns a fresh momentum state. Within-stage checkpoints
    must restore both states through their existing recovery path.
    Only new experiments supplying a stage inventory merge short final updates.
    """
    rate(stage, 0, budget)
    if type(classification) is not bool:
        raise ValueError("one specialist required")
    if inventory is not None and (
        inventory.first.stage != stage or inventory.goal(classification) != budget
    ):
        raise ValueError("inconsistent specialist inventory")
    trainer = learner.Training(classification, device=device, profile=profile)
    trainer.net.use_fp32_query_scaling()
    if parent is not None:
        trainer.net.load_state_dict(parent, strict=True)
    trainer.optimizer = Optimizer(
        trainer.net, stage, budget, rising=rising, classification=classification
    )
    trainer.watch = stability.Watch()
    trainer.clip = CLIP[stage]
    trainer.stage = stage
    if inventory is not None:
        return InventoryWindow(trainer, inventory.endpoints(classification))
    return Window(trainer, initial=0, target=TARGET)
