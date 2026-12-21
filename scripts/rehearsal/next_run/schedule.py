"""One warmup and cosine per specialist and stage, keyed by applied table count."""

import math

from graph_supply import learner, stability

from rehearsal import plan

from .clock import (
    CLIP,
    FLOOR,
    PEAK,
    REGRESSION_A_PEAK,
    REGRESSION_A_WARMUP,
    RISING_VERSION,
    TARGET,
    VERSION,
)


def rate(stage, completed, total, *, early_regression=False):
    """The same phase for k of n updates and 64k of 64n tables."""
    if (
        stage not in PEAK
        or (early_regression and stage != "A")
        or type(total) is not int
        or total < 1
        or type(completed) not in (int, float)
        or not 0 <= completed <= total
    ):
        raise ValueError("invalid specialist clock")
    t = completed / total
    peak = REGRESSION_A_PEAK if early_regression else PEAK[stage]
    warm = REGRESSION_A_WARMUP if early_regression else 0.01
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
        super().__init__(net, REGRESSION_A_PEAK if self.early_regression else PEAK[stage], budget)

    def rates(self, step):
        return {"muon": rate(self.stage, step, self.steps, early_regression=self.early_regression)}


class Window(learner.Window):
    def add(self, batch, *, last, table_goal=None, **options):
        expected = self.trainer.optimizer.steps
        if table_goal != expected or self.tables + self.pending + len(batch.values) > expected:
            raise ValueError("inconsistent specialist clock")
        return super().add(batch, last=last, table_goal=expected, **options)


def create(stage, classification, budget, *, device, profile="medium", parent=None, rising=False):
    """Start a new measurement, or transfer weights at a reviewed stage change.

    A new optimizer owns a fresh momentum state. Within-stage checkpoints
    must restore both states through their existing recovery path.
    """
    rate(stage, 0, budget)
    if type(classification) is not bool:
        raise ValueError("one specialist required")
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
    return Window(trainer, initial=0, target=TARGET)
