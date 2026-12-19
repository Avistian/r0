"""What-if schedule replay with observed proposal durations and GPU group times.

An offline queueing model cannot qualify MFU. It reuses recorded outcomes
(including overflows and speculative attempts), ignoring transport costs.
Only use the results to design a fresh live test.
"""

import argparse
import heapq
import json
from collections import defaultdict, deque
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from graph_supply import campaign, equal, speculative, variable
from graph_supply import variable_pool as pool

from graph_supply_audit import report


@dataclass(frozen=True)
class Policy:
    name: str
    pages: int
    ahead: int = 0
    wide: int = 0
    last: int = 0
    rare: int = 0


@lru_cache(maxsize=200_000)
def _exact(address):
    return equal.CONTROL.proposal(address).family == "analytic/gp"


class Work:
    def __init__(self, path):
        phase = json.loads((path / "reservation.json").read_bytes())["phase"]
        self.phase = phase
        self.case = pool.configuration(phase)
        if self.case.stage != "A" or self.case.offset < campaign.FIRST:
            raise ValueError("use a Stage A campaign with overflow grants")
        self.groups = self.case.series()
        turns = defaultdict(dict)
        self.gpu = {}
        self.recorded = {}
        for r in map(json.loads, (path / "measurements.jsonl").read_bytes().splitlines()):
            if r["section"] in ("attempt", "extra-attempt"):
                turns[r["slot"]][r["attempt"]] = r
            if r["section"] == "update":
                self.gpu[r["gid"]] = r["train_s"]
            if r["section"] == "live":
                self.recorded = r
        self.per_slot = [turns[i] for i in range(self.case.count)]
        self.gpu_total = sum(self.gpu.values())
        self.tasks = []
        self.times = {}
        for i, g in enumerate(self.groups):
            tasks = []
            for b in sorted(
                variable.bundles(g),
                key=lambda b: pool.scheduling_weight(b, self.case.role),
                reverse=True,
            ):
                task = pool.Task(i, i, len(g.slots), (), b)
                self.times[task] = sum(r["wall"] for slot in b.slots for r in turns[slot].values())
                tasks.append(task)
            self.tasks.append(tasks)
        if self.recorded["tables"] != self.case.count or len(self.gpu) != len(self.groups):
            raise ValueError("use complete, previously audited windows")

    def urgent(self, task, policy):
        b = task.bundle
        slot = b.slots[0]
        role, _, balance = self.case.role(slot)
        if role == "equal":
            if task.gid >= len(self.groups) - policy.last or policy.wide and b.width >= policy.wide:
                return True
            return b.rows <= 1024 and any(
                _exact(campaign.address(self.case.offset, self.case.count, slot, j, None))
                for j in range(policy.ahead)
            )
        return bool(
            balance == "rare"
            and policy.rare
            and (task.gid >= len(self.groups) - policy.last or b.width >= policy.rare)
        )

    def estimate(self, policy, *, factor=1.0, startup=True):
        if factor <= 0 or policy.pages < 1:
            raise ValueError("invalid simulated service or page count")
        case = self.case
        board = speculative.Board(case)
        todo = deque()
        left = [len(t) for t in self.tasks]
        ready = []
        active = []
        scheduled = 0
        service = 0
        completed = 0
        free = 0.0
        # Let workers start three seconds into the recorded cold interval.
        # Recharge actual input service and ignore all network/page overhead.
        begin = max(self.recorded["cold_s"] - 3, 0) if startup else 0
        want = begin
        waited = 0
        worst = 0
        worst_gid = None
        now = 0

        def admit(i):
            if i >= len(self.groups):
                return
            for t in self.tasks[i]:
                if board.add(t):
                    # Only allow retained, actually observed attempts.
                    board.open[t].first = len(self.per_slot[t.bundle.slots[0]])
                elif self.urgent(t, policy):
                    todo.appendleft(t)
                else:
                    todo.append(t)

        for i in range(policy.pages):
            admit(i)

        while completed < len(self.groups):
            if ready and want <= now:
                gid = heapq.heappop(ready)
                if now - want > worst:
                    worst = now - want
                    worst_gid = gid
                waited += now - want
                want = now + self.gpu[gid]
                admit(completed + policy.pages)
                completed += 1
                free = want
            while len(active) < case.workers and (current := board.take(todo)) is not None:
                scheduled += 1
                if isinstance(current, speculative.Probe):
                    slot = current.task.bundle.slots[0]
                    item = self.per_slot[slot][current.attempt]
                    duration = item["wall"]
                else:
                    duration = self.times[current]
                dt = duration * factor
                service += dt
                heapq.heappush(active, (now + dt, scheduled, current))
            if ready and (not active or want <= active[0][0]):
                now = want
                continue
            if not active:
                if completed == len(self.groups):
                    break
                raise ValueError("deadlocked model")
            now, _, current = heapq.heappop(active)
            if isinstance(current, speculative.Probe):
                slot = current.task.bundle.slots[0]
                r = self.per_slot[slot][current.attempt]
                result = board.accept(current, 0, r, True if r["status"] == "accepted" else None)
                if result is None:
                    continue
                current = current.task
            left[current.gid] -= 1
            if not left[current.gid]:
                heapq.heappush(ready, current.gid)
        elapsed = free - begin
        cpu_floor = service / case.workers
        return dict(
            phase=self.phase,
            policy=policy.name,
            service_multiplier=factor,
            startup_seconds=begin,
            live_wait_pct=100 * self.recorded["wait_fraction"],
            modeled_wait_pct=100 * waited / elapsed,
            modeled_s=elapsed,
            max_wait_s=worst,
            max_gid=worst_gid,
            service_s=service,
            ceiling=self.case.count / cpu_floor,
            ideal_sustained_wait_floor_pct=max(0, 100 * (1 - self.gpu_total / cpu_floor)),
            modeled_tables_s=self.case.count / elapsed,
        )


def variants():
    return (
        Policy("none", 32),
        Policy("gp4", 64, 4),
        Policy("gp16", 64, 16),
        Policy("wide", 64, 16, 64, 0, 96),
        Policy("tail", 64, 16, 0, 16, 256),
        Policy("both", 64, 16, 64, 16, 96),
        Policy("large", 64, 8, 96, 24, 128),
        Policy("equal", 64, 0, 1, 16, 128),
        Policy("shapes", 64, 0, 64, 16, 96),
        Policy("shapes24", 64, 0, 48, 24, 64),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("paths", type=Path, nargs="+")
    args = p.parse_args()
    output = []
    for path in args.paths:
        work = Work(path)
        for policy in variants():
            for multiplier in (1, 0.9):
                result = work.estimate(policy, factor=multiplier)
                output.append(result)
                print(
                    result["phase"],
                    policy.name,
                    multiplier,
                    *[
                        round(result[k], 2)
                        for k in (
                            "modeled_wait_pct",
                            "max_wait_s",
                            "ideal_sustained_wait_floor_pct",
                        )
                    ],
                    flush=True,
                )
    args.out.mkdir(exist_ok=False)
    report._write(args.out, "queue-model", output)
