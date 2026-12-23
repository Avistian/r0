"""Bind the main learner to the chosen table count, phase and shape inventory."""

from graph_supply import campaign, deferred, on_track, relay, session_inventory, stage_checkpoint
from rehearsal.next_run import clock, schedule

from . import locks, plan


def descriptor(total, records):
    return dict(
        total=total,
        version=plan.VERSION,
        digests={s: [r["shape_sha256"] for r in records if r["stage"] == s] for s in "ABC"},
    )


class Campaign:
    """The training process reconstructs exactly the same windows as the operator."""

    VERSION = plan.VERSION
    PROFILE = "paper"
    PRODUCTION = True
    BOUNDED = True
    OPTIMIZER = clock.RISING_VERSION + "-merge-tail-v1"

    def __init__(self, selection):
        if (
            not isinstance(selection, dict)
            or set(selection) != {"total", "version", "digests"}
            or selection["version"] != self.VERSION
            or not isinstance(selection["digests"], dict)
            or set(selection["digests"]) != set("ABC")
        ):
            raise ValueError("unapproved production selection")
        self.total = selection["total"]
        self.layout = plan.select(self.total)
        self.COUNTS = self.layout.counts
        self.rows = {}
        self.stages = {}
        for stage, marks in selection["digests"].items():
            rows = locks.verify(self.total, stage, marks)
            self.rows[stage] = rows
            inv = session_inventory.Inventory(rows)
            inv.require_stage(self.layout)
            self.stages[stage] = inv

    def Layout(self):
        return self.layout

    def inventory(self, stage):
        if stage not in self.rows:
            raise ValueError("invalid stage")
        return self.rows[stage]

    def chain(self, stage, cursor, count, cores=64):
        if (
            type(cursor) is not int
            or type(count) is not int
            or cursor < 0
            or count < 1
            or cores != 64
        ):
            raise ValueError("invalid production segment")
        rows = self.inventory(stage)
        inv = self.stages[stage]
        start = self.layout.at(inv.first.first + cursor)
        i = start.index - inv.first.index
        if start.stage != stage or i + count > len(rows):
            raise ValueError("production segment crosses a stage boundary")
        cases = tuple(
            self.layout.case(self.layout.at(r["first"]), cores) for r in rows[i : i + count]
        )
        series = relay.Series(cases)
        inv.verify(cursor, series)
        return series

    def _plan(self, stage, head):
        inv = self.stages[stage]
        return dict(
            stage=stage,
            steps=inv.goal(head),
            target=clock.TARGET,
            seed=inv.first.seed,
            offset=campaign.window_start(inv.first.first, inv.count),
            version=self.VERSION,
        )

    def bound_plan(self, stage, head):
        return dict(
            self.stages[stage].bind(self._plan(stage, head)),
            validation_panel=deferred.VERSION,
            allocation=session_inventory.allocation_key(self.layout),
        )

    def check_resume(self, stage, state):
        inv = self.stages[stage]
        cursor = state["cursor"]
        inv.boundary(cursor)
        if state["journal"].get("prepared_tables") != cursor or stage_checkpoint._pair_progress(
            state["identity"], state["heads"]
        ) != (state["step"], cursor):
            raise ValueError("unverified production cursor")
        for key, name in on_track.HEADS.items():
            spec = state["identity"][name]
            if (
                spec["plan"] != self.bound_plan(stage, key)
                or spec["profile"] != self.PROFILE
                or spec["head"] is not key
                or spec["optimizer"] != self.OPTIMIZER
                or spec["target"] != clock.TARGET
                or spec["clip"] != clock.CLIP[stage]
                or spec["peak"] != clock.PEAK[stage]
                or spec["layout"] != "v2"
            ):
                raise ValueError("different production checkpoint identity")
        inv.check_counts(
            cursor, tuple(state["heads"][name]["tables"] for name in on_track.HEADS.values())
        )

    def create(self, stage, rows, device):
        if rows != self.inventory(stage):
            raise ValueError("different stage inventory")
        inv = self.stages[stage]
        windows = {}
        plans = {}
        for head in (True, False):
            goal = inv.goal(head)
            windows[head] = schedule.create(
                stage, head, goal, device=device, profile=self.PROFILE, rising=True, inventory=inv
            )
            windows[head].trainer.net.use_fp32_query_scaling(recompute=True)
            plans[head] = self._plan(stage, head)
        return plans, windows
