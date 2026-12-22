"""Replayable shape, source, optimizer and cursor identities for one short curriculum."""

from dataclasses import dataclass, replace
from functools import lru_cache

from graph_supply import campaign, curriculum, learner, relay, session_inventory, stability
from mixture367.tabicl_optimization import FullMuon

from . import budget

COUNTS = (981200, 16400, 2400)
SEED = 3678001
VERSION = "rehearsal-1m-v1"
POLICY = dict(recipe="C128M6", balanced=True, measured=True, screened=True)
PROFILE = "medium"
PRODUCTION = False
BOUNDED = budget.RISING
PAGES = dict(A=96, B=128, C=96)
TARGET = dict(A=32, B=32, C=16)
if budget.RISING:
    from . import rising

    COUNTS, SEED, VERSION = rising.COUNTS, rising.SEED, rising.VERSION
    PAGES = dict.fromkeys("ABC", 64)


@dataclass(frozen=True)
class Layout(curriculum.Layout):
    """The pilot trains the first 10k. No replay of that prefix in later chains."""

    counts: tuple[int, int, int] = COUNTS
    seed: int = SEED

    def __post_init__(self):
        if self.counts != COUNTS or self.seed != SEED:
            raise ValueError("unexpected rehearsal allocation")

    def windows(self):
        if budget.RISING:
            yield from rising.windows()
            return
        first = campaign.REHEARSAL
        i = 0
        for stage, lengths in (
            ("A", (10000, *([40000] * 24), 11200)),
            ("B", (*([2400] * 6), 2000)),
            ("C", (1200, 1200)),
        ):
            for count in lengths:
                yield curriculum.Window(i, stage, first, count, self.seed + i)
                i += 1
                first += count

    def expected_case(self, window, options):
        if budget.RISING:
            return rising.case(window)
        return window.case(**options)

    def at(self, cursor):
        for w in self.windows():
            if type(cursor) is int and cursor == w.first:
                return w
        raise ValueError("expected exact start of rehearsal window")


def case(window, cores=64):
    if budget.RISING:
        return rising.case(window, cores)
    c = window.case(**POLICY)
    return replace(c, workers=cores - (3 if c.stage == "A" else 4), pages=PAGES[c.stage])


def selected(stage):
    if stage not in TARGET:
        raise ValueError("unknown stage")
    return [w for w in Layout().windows() if w.stage == stage]


def chain(stage, cursor, count, cores=64):
    windows = selected(stage)
    w = Layout().at(windows[0].first + cursor)
    if w.stage != stage or not 1 <= count <= len(windows) - windows.index(w):
        raise ValueError("unexpected rehearsal chain")
    start = windows.index(w)
    return relay.Series(tuple(case(x, cores) for x in windows[start : start + count]))


@lru_cache(maxsize=3)
def inventory(stage):
    return [
        dict(
            index=w.index,
            stage=stage,
            first=w.first,
            tables=w.count,
            seed=w.seed,
            shape_sha256=w.identity(case(w).series(), **POLICY),
        )
        for w in selected(stage)
    ]


class Muon(FullMuon):
    """Use the verified #35 packed FP32 moments and the paired learner clock."""

    identity = "muon-v2-fp32"

    def __init__(self, net, peak, steps):
        super().__init__(net, peak, cosine_steps=steps, fp32=True)
        self.steps = steps

    @property
    def state(self):
        return self.groups["muon"].state

    @property
    def param_groups(self):
        return self.groups["muon"].param_groups


OPTIMIZER = Muon.identity
if budget.RISING:
    from .next_run import clock

    OPTIMIZER = clock.RISING_VERSION
    TARGET = dict.fromkeys("ABC", clock.TARGET)


def create(stage, rows, device):
    inv = session_inventory.Inventory(rows)
    inv.require_stage(Layout())
    if inv.first.stage != stage:
        raise ValueError("wrong stage")
    plans, windows = {}, {}
    _, peak, clip = stability.STAGES[stage]
    for head in (True, False):
        if budget.RISING:
            from .next_run import schedule

            steps = inv.goal(head)
            windows[head] = schedule.create(
                stage, head, steps, device=device, profile=PROFILE, rising=True
            )
        else:
            steps = max(2, inv.max_steps(head, TARGET[stage]))
            trainer = learner.Training(head, device=device, profile=PROFILE)
            trainer.net.use_fp32_query_scaling()
            trainer.optimizer = Muon(trainer.net, 0.0008 if stage == "A" else peak, steps)
            trainer.watch = stability.Watch()
            trainer.clip = clip
            trainer.stage = stage
            windows[head] = learner.Window(trainer, initial=0, target=TARGET[stage])
        plans[head] = dict(
            stage=stage,
            steps=steps,
            target=TARGET[stage],
            seed=inv.first.seed,
            offset=campaign.window_start(inv.first.first, inv.count),
            version=VERSION,
        )
    return plans, windows
