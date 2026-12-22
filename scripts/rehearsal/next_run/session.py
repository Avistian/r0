"""Short live checks. No continuation, checkpoint promotion or real data access."""

import time
from bisect import bisect_right

import torch
from graph_supply import a100, input_receipts, stability

from rehearsal import content

from . import retain, schedule, targets


class Session:
    def __init__(self, series, device, *, profile="medium"):
        if len(series.cases) != 1:
            raise ValueError("one diagnostic window required")
        self.device = device
        self.series = series
        case = series.cases[0]
        self.stage = case.stage
        role = case.role
        self.heads = tuple(bool(role(g.slots[0])[1]) for g in series.groups)
        self.goals = {False: 0, True: 0}
        for g, head in zip(series.groups, self.heads, strict=True):
            if any(bool(role(s)[1]) != head for s in g.slots):
                raise ValueError("mixed task in timing trial")
            self.goals[head] += len(g.slots)
        if sum(self.goals.values()) != series.total:
            raise ValueError("missing trial data")
        self.windows = {
            k: schedule.create(case.stage, k, goal, device=device, profile=profile)
            for k, goal in self.goals.items()
        }
        self.unique = content.Unique()
        self.worst = retain.Worst()
        self.pending = {}
        self.receipts = input_receipts.Receipts(series)
        self.cursor = 0

    def verify_series(self, series, *, replay=None):
        if self.series is not series or replay is not None or self.receipts.position:
            raise ValueError("different series or unapproved replay")

    def prepare_batch(self, cpu):
        """Called only by the pinned loader, after fingerprinting and before releasing a page."""
        features = self.unique.admit(cpu.values)
        data, stats = targets.prepare(cpu)
        self.worst.observe(cpu, stats)
        addresses = tuple(r["address"] for r in cpu.records)
        if addresses in self.pending:
            raise ValueError("duplicate staging addresses")
        self.pending[addresses] = features, stats
        return data

    def add(self, batch, *, last, source, **options):
        gid = source.gid
        if source.addresses not in self.pending or batch is not source.batch:
            raise ValueError("unbound learner input")
        phase = bisect_right(self.series.limits, gid)
        if phase != bisect_right(self.series.limits, self.receipts.position):
            raise ValueError("crossed a phase boundary")
        self.receipts.accept(source, batch, last)
        keys, stats = self.pending.pop(source.addresses)
        head = self.heads[gid]
        window = self.windows[head]
        tables = window.tables + window.pending + len(keys)
        if len(keys) != len(batch.values) or (tables == self.goals[head]) != last:
            raise ValueError("wrong specialist delivery")
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        start = time.monotonic()
        result = window.add(batch, last=last, table_goal=self.goals[head], **options)
        if self.device.type == "cuda":
            torch.cuda.current_stream().synchronize()
            if a100.memory()["peak_gib"] > 72:
                raise stability.Stop("live trial peak above 72 GiB")
        elapsed = time.monotonic() - start
        rate = window.trainer.optimizer.param_groups[0]["lr"] if result["stepped"] else None
        if rate is not None and rate != schedule.rate(self.stage, tables, self.goals[head]):
            raise ValueError("different applied learning rate")
        self.cursor += result["count"]
        applied = sum(w.tables for w in self.windows.values())
        return dict(
            **result,
            features=keys,
            model_s=elapsed,
            phase=phase,
            query_stats=stats,
            learning_rate=rate,
            applied=applied,
            progress_suffix=(
                f" diagnostic_applied={applied}/{self.series.total} phase={phase + 1} "
                f"lr={rate} bounded_queries={stats.get('bounded_queries', 0)} "
                f"max_abs_z={stats.get('max_abs_z')}"
            ),
        )

    def boundary(self, expected, *, end=False):
        if (
            not end
            or self.pending
            or self.cursor != expected
            or self.cursor != len(self.unique.seen)
            or expected != self.series.total
            or not self.receipts.boundary
            or self.receipts.consumed != expected
            or any(w.pending or w.tables != self.goals[k] for k, w in self.windows.items())
        ):
            raise ValueError("incomplete diagnostic delivery")
