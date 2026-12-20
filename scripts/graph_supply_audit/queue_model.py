"""What-if schedule replay with observed proposal durations and GPU group times.

An offline queueing model cannot qualify MFU. It reuses recorded outcomes
(including overflows and speculative attempts), ignoring transport costs.
Only use the results to design a fresh live test.
"""

import argparse
import heapq
import json
import math
from collections import defaultdict, deque
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path

from graph_supply import campaign, equal, relay, speculative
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
    prime: int = 0
    release: bool = False


@lru_cache(maxsize=200_000)
def _exact(address):
    return equal.CONTROL.proposal(address).family == "analytic/gp"


@dataclass(frozen=True)
class Trace:
    """One measured window. Repetition below only reuses timing observations."""

    name: str
    case: object
    groups: list
    turns: dict
    gpu: list
    recorded: dict


def read(path):
    phase = json.loads((path / "reservation.json").read_bytes())["phase"]
    sources = pool.cases(phase)
    if any(c.stage != "A" or c.offset < campaign.FIRST for c in sources):
        raise ValueError("use a Stage A campaign with overflow grants")
    series = relay.Series(sources)
    turns = [defaultdict(dict) for _ in sources]
    gpu = {}
    recorded = {}
    with (path / "measurements.jsonl").open() as stream:
        for r in map(json.loads, stream):
            if r["section"] in ("attempt", "extra-attempt"):
                b = series.index(r["gid"])
                calls = turns[b][r["slot"]]
                if r["attempt"] in calls or not 0 <= r["wall"] < math.inf:
                    raise ValueError("duplicate or invalid service time")
                calls[r["attempt"]] = r
            if r["section"] == "update":
                i = r["gid"]
                if (
                    i in gpu
                    or tuple(r["slots"]) != series.groups[i].slots
                    or not 0 < r["train_s"] < math.inf
                ):
                    raise ValueError("invalid learner timing or slots")
                gpu[i] = r["train_s"]
            if r["section"] == "live":
                recorded = r
    if recorded.get("tables") != series.total or len(gpu) != len(series.groups):
        raise ValueError("use complete, previously audited windows")
    result = []
    base = 0
    for i, (case, end, slots) in enumerate(zip(sources, series.ends, turns, strict=True)):
        if set(slots) != set(range(case.count)) or any(
            sorted(row) != list(range(len(row)))
            or not any(r["status"] == "accepted" for r in row.values())
            for row in slots.values()
        ):
            raise ValueError("incomplete trial slots")
        name = phase if len(sources) == 1 else f"{phase}-{i}"
        result.append(
            Trace(
                name,
                case,
                series.groups[base:end],
                slots,
                [gpu[j] for j in range(base, end)],
                recorded,
            )
        )
        base = end
    return result


@dataclass(frozen=True)
class Release:
    """An existing worker stays busy on its overflowing slot after releasing a suffix."""

    task: object
    suffix: object
    rest_s: float


class Work:
    def __init__(self, traces):
        self.traces = tuple(traces)
        self.phase = "+".join(s.name for s in traces)
        self.case = traces[0].case
        self.recorded = traces[0].recorded
        self.tasks = []
        self.times = {}
        self.gpu = []
        self.ends = []
        self.count = 0
        self.service = 0.0
        for segment, s in enumerate(traces):
            if s.case.recipe != self.case.recipe or len(s.groups) != len(s.gpu):
                raise ValueError("incompatible recorded windows")
            self.gpu.extend(s.gpu)
            self.count += s.case.count
            for g in s.groups:
                tasks = []
                for b in sorted(
                    s.case.bundles(g),
                    key=lambda b: speculative.scheduling_weight(b, s.case.role),
                    reverse=True,
                ):
                    i = len(self.tasks)
                    task = pool.Task(i, i, len(g.slots), (), b, segment)
                    cost = sum(r["wall"] for slot in b.slots for r in s.turns[slot].values())
                    self.times[task] = cost
                    self.service += cost
                    tasks.append(task)
                self.tasks.append(tasks)
            self.ends.append(len(self.tasks))
        self.gpu_total = sum(self.gpu)

    def timeline(self, task):
        return self.traces[task.segment].turns[task.bundle.slots[0]]

    def urgent(self, task, policy):
        b = task.bundle
        slot = b.slots[0]
        case = self.traces[task.segment].case
        role, _, balance = case.role(slot)
        if role == "equal":
            if task.gid >= len(self.tasks) - policy.last or policy.wide and b.width >= policy.wide:
                return True
            return b.rows <= 1024 and any(
                _exact(campaign.address(case.offset, case.count, slot, j, None))
                for j in range(policy.ahead)
            )
        return bool(
            balance == "rare"
            and policy.rare
            and (task.gid >= len(self.tasks) - policy.last or b.width >= policy.rare)
        )

    def partition(self, task):
        if len(task.bundle.slots) == 1 and task in self.times:
            return task, self.times[task]
        rows = self.traces[task.segment].turns
        work = 0.0
        for i, s in enumerate(task.bundle.slots, 1):
            attempts = rows[s]
            if i < len(task.bundle.slots) and len(attempts) > campaign.ATTEMPTS:
                if attempts[campaign.ATTEMPTS].get("origin") is not None:
                    raise ValueError("overflow cannot be a continuation")
                work += sum(attempts[j]["wall"] for j in range(campaign.ATTEMPTS))
                rest = sum(attempts[j]["wall"] for j in range(campaign.ATTEMPTS, len(attempts)))
                return Release(task.portion(0, i), task.portion(i), rest), work
            work += sum(row["wall"] for row in attempts.values())
        return task, work

    def estimate(
        self,
        policy,
        *,
        factor=1.0,
        startup=True,
        workers=None,
        chain=1,
        gpu_factor=1.0,
        prefill=False,
    ):
        workers = self.case.workers if workers is None else workers
        if not (
            0 < factor < math.inf
            and 0 < gpu_factor < math.inf
            and policy.pages >= 1
            and type(policy.prime) is int
            and policy.prime >= 0
            and type(chain) is int
            and chain >= 1
            and type(workers) is int
            and 1 <= workers <= 61
        ):
            raise ValueError("invalid simulated service or page count")
        case = replace(self.case, workers=workers)
        boundaries = self.ends[chain - 1 :: chain]
        if not boundaries or boundaries[-1] != self.ends[-1]:
            boundaries.append(self.ends[-1])
        segment = 0
        transition_s = 0.0
        board = speculative.Board(case)
        todo = deque()
        left = [len(t) for t in self.tasks]
        ready = []
        active = []
        scheduled = releases = 0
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

        peak = active_tables = 0

        def admit(i):
            nonlocal peak, active_tables
            if i >= len(self.tasks):
                return
            active_tables += self.tasks[i][0].size
            peak = max(peak, active_tables)
            for t in self.tasks[i]:
                # Only Stage A has Equal-weight slots. Match Farm._open even
                # when a later stage uses the same slot number for a graph.
                if case.stage == "A" and board.add(t):
                    # Only allow retained, actually observed attempts.
                    board.open[t].first = len(self.timeline(t))
                elif self.urgent(t, policy):
                    todo.appendleft(t)
                else:
                    todo.append(t)

        for i in range(policy.pages):
            admit(i)

        initial = [t[0].size for t in self.tasks[: min(boundaries[0], policy.pages)]]
        speculative.prime(todo, initial, policy.prime)
        fill_tables = min(case.prefill, max(1, sum(initial) // 3)) if prefill else 0
        remaining = fill_tables
        first_ready = fill_time = None
        while completed < len(self.tasks):
            dispatchable = not remaining and ready and ready[0] < boundaries[segment]
            if dispatchable and want <= now:
                gid = heapq.heappop(ready)
                if now - want > worst:
                    worst = now - want
                    worst_gid = gid
                if segment and completed == boundaries[segment - 1]:
                    transition_s += now - want
                waited += now - want
                want = now + self.gpu[gid] * gpu_factor
                active_tables -= self.tasks[gid][0].size
                admit(completed + policy.pages)
                completed += 1
                free = want
            while len(active) < case.workers and (current := board.take(todo)) is not None:
                scheduled += 1
                if isinstance(current, speculative.Probe):
                    item = self.timeline(current.task)[current.attempt]
                    duration = item["wall"]
                elif policy.release:
                    current, duration = self.partition(current)
                else:
                    duration = self.times[current]
                dt = duration * factor
                service += dt
                heapq.heappush(active, (now + dt, scheduled, current))
            if completed == len(self.tasks):
                break
            if completed == boundaries[segment]:
                segment += 1
            if (
                not remaining
                and ready
                and ready[0] < boundaries[segment]
                and (not active or want <= active[0][0])
            ):
                now = want
                continue
            if not active:
                raise ValueError("deadlocked model")
            now, ident, current = heapq.heappop(active)
            if isinstance(current, Release):
                releases += 1
                left[current.task.gid] += 1
                todo.appendleft(current.suffix)
                rest = current.rest_s * factor
                service += rest
                heapq.heappush(active, (now + rest, ident, current.task))
                continue
            if isinstance(current, speculative.Probe):
                r = self.timeline(current.task)[current.attempt]
                result = board.accept(current, 0, r, True if r["status"] == "accepted" else None)
                if result is None:
                    continue
                current = current.task
            left[current.gid] -= 1
            if not left[current.gid]:
                heapq.heappush(ready, current.gid)
                if current.gid < boundaries[0]:
                    if first_ready is None:
                        first_ready = now
                    if remaining:
                        remaining = max(0, remaining - current.size)
                        if not remaining:
                            fill_time = now
                            begin = want = max(want, now)
        elapsed = free - begin
        details = (
            dict(first_ready_s=first_ready, fill_s=fill_time, fill_tables=fill_tables)
            if prefill
            else {}
        )
        if policy.release:
            details["releases"] = releases
        cpu_floor = max(service, self.service * factor) / case.workers
        return dict(
            phase=self.phase,
            policy=policy.name,
            service_multiplier=factor,
            startup_seconds=begin,
            live_wait_pct=100 * self.recorded["wait_fraction"]
            if "wait_fraction" in self.recorded
            else None,
            modeled_wait_pct=100 * waited / elapsed,
            modeled_s=elapsed,
            max_wait_s=worst,
            max_gid=worst_gid,
            service_s=service,
            ceiling=self.count / cpu_floor,
            ideal_sustained_wait_floor_pct=max(
                0, 100 * (1 - self.gpu_total * gpu_factor / cpu_floor)
            ),
            modeled_tables_s=self.count / elapsed,
            boundary_wait_s=transition_s,
            scheduled_groups=completed,
            pages=policy.pages,
            peak_in_flight=peak,
            workers=workers,
            chain=chain,
            gpu_factor=gpu_factor,
            reference_service_s=self.service * factor,
            **details,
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


def stress(paths, out, *, release=False):
    """Stress the two original 40k traces and the linked 10k prefix separately."""
    from graph_supply import demand

    from . import exposure

    a, b, p = map(read, paths)
    if [r.name for r in a + b + p] != ["contextA", "contextA2", "linked-0", "linked-1"]:
        raise ValueError("use the two 40k trials and the linked test, in order")
    policy = Policy("wide", 64, 16, 64, 0, 96, prime=1200 if release else 0, release=release)
    output = []
    trials = (
        ("first", a, 1),
        ("second", b, 1),
        ("linked", p, 1),
        ("original-80", a + b, 1),
        ("original-121", a + b + a, 1),
        ("original-212", b + a + b, 1),
        ("short-40", p[:1] * 4, 4),
        ("short-120", p[:1] * 12, 4),
    )
    for name, sources, width in trials:
        study = Work(sources)
        primary = study.case.workers
        gflops = exposure.expected(study.case.recipe, 4096) / 1e9
        scenarios = [(1, primary, 0)]
        if study.count == 120000:
            scenarios.extend([(1.1, primary, 0), (1.2, primary, 0), (1, 61, 30), (1, 61, 50)])
            if name == "short-120":
                scenarios.extend(
                    [(1.4, primary, 0), (1, 41, 0), (1.2, 41, 0), (1, 45, 0), (1.2, 45, 0)]
                )
        jobs = [(factor, workers, target, 64) for factor, workers, target in scenarios]
        if study.count == 120000:
            jobs.extend(
                (factor, workers, 0, 96) for factor, workers, target in scenarios if not target
            )
        for factor, workers, target, pages in jobs:
            # Preserve the recorded variation between groups. Change the
            # aggregate demand to that of a learner at the given target.
            gpu = 1.0
            if target:
                gpu = study.count * gflops * 1e9 / (target / 100 * demand.PEAK * study.gpu_total)
            r = study.estimate(
                replace(policy, pages=pages),
                factor=factor,
                workers=workers,
                chain=width,
                gpu_factor=gpu,
                prefill=release,
            )
            results = dict(
                label=name,
                tables_modeled=study.count,
                tables_observed=sum(t.case.count for t in {s.name: s for s in sources}.values()),
                target_mfu_pct=target or None,
                reference_wait_pct=r["live_wait_pct"]
                if name in ("first", "second", "linked")
                else None,
            )
            if release:
                results.update(
                    first_ready_s=r["first_ready_s"], fill_s=r["fill_s"], releases=r["releases"]
                )
            for k in (
                "workers",
                "service_multiplier",
                "startup_seconds",
                "gpu_factor",
                "scheduled_groups",
                "pages",
                "peak_in_flight",
                "max_gid",
                "reference_service_s",
                "service_s",
                "ceiling",
                "ideal_sustained_wait_floor_pct",
                "modeled_s",
                "modeled_wait_pct",
                "modeled_tables_s",
                "boundary_wait_s",
                "max_wait_s",
            ):
                results[k] = r[k]
            print(
                name,
                pages,
                workers,
                factor,
                target,
                round(r["modeled_wait_pct"], 3),
                round(r["modeled_tables_s"], 3),
                flush=True,
            )
            output.append(results)
    out.mkdir(exist_ok=False)
    report._write(out, "queue-release" if release else "queue-stress", output)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("paths", type=Path, nargs="+")
    p.add_argument("--relay", action="store_true", help="Re-time the 40k, 40k and linked receipts")
    p.add_argument(
        "--release",
        action="store_true",
        help="Prime the first 1200 tables and free independent slots on overflow",
    )
    args = p.parse_args()
    if args.relay or args.release:
        stress(args.paths, args.out, release=args.release)
        raise SystemExit(0)
    output = []
    for path in args.paths:
        work = Work(read(path))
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
