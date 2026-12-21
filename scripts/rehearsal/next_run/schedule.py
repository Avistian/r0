"""One warmup and cosine per specialist and stage, keyed by applied table count."""

import math

from graph_supply import learner, stability

from rehearsal import plan

PEAK = dict(A=8e-4, B=1e-4, C=2e-5)
CLIP = dict(A=10, B=10, C=1)
FLOOR = 1e-7
TARGET = 64
VERSION = "tabiclv2-peaks-table-cosine-v2"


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
    peak = PEAK[stage]
    if t <= 0.01:
        return peak * (t / 0.01)
    remaining = (1 + math.cos(math.pi * (t - 0.01) / 0.99)) / 2
    return FLOOR + (peak - FLOOR) * remaining


class Optimizer(plan.Muon):
    identity = VERSION

    def __init__(self, net, stage, budget):
        self.stage = stage
        super().__init__(net, PEAK[stage], budget)

    def rates(self, step):
        return {"muon": rate(self.stage, step, self.steps)}


class Window(learner.Window):
    def add(self, batch, *, last, table_goal=None, **options):
        expected = self.trainer.optimizer.steps
        if table_goal != expected or self.tables + self.pending + len(batch.values) > expected:
            raise ValueError("inconsistent specialist clock")
        return super().add(batch, last=last, table_goal=expected, **options)


def create(stage, classification, budget, *, device, profile="medium", parent=None):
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
    trainer.optimizer = Optimizer(trainer.net, stage, budget)
    trainer.watch = stability.Watch()
    trainer.clip = CLIP[stage]
    trainer.stage = stage
    return Window(trainer, initial=0, target=TARGET)
