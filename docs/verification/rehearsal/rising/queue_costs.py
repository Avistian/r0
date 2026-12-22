"""Account for producer time per delivered training slot using local job receipts."""

import gzip
import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from statistics import median


def source(root, attempt, segment):
    """Check the compressed journal before consuming any of it."""
    name = attempt["job"]
    if (
        not re.fullmatch(r"[a-z0-9-]+", name)
        or name != segment["job"]
        or attempt["stage"] != segment["stage"]
        or int(attempt["exit_code"])
        or int(attempt["delivered"]) != int(segment["tables"])
    ):
        raise ValueError("unmatched producer job")
    receipt = json.loads((root / name / "result.json").read_bytes())
    label = name + "/trace.jsonl.gz"
    with (root / label).open("rb") as raw:
        if (
            receipt["exit_code"]
            or receipt["app"] != attempt["app"]
            or hashlib.file_digest(raw, "sha256").hexdigest() != receipt["files"][label]
        ):
            raise ValueError("unverified producer journal")
        raw.seek(0)
        with gzip.GzipFile(fileobj=raw) as stream:
            for line in stream:
                yield json.loads(line)


def role(r):
    group = r["group"]
    if group in {"native", "equal", "history", "nine-wide"}:
        return group
    if group != "typed":
        raise ValueError("unknown producer")
    if r["classes"] == 2:
        if r.get("balance") not in {"rare", "other"}:
            raise ValueError("missing binary stratum")
        return "typed-" + r["balance"]
    return "typed-multi" if r["classes"] else "typed-regression"


class Census:
    def __init__(self):
        self.by_role = defaultdict(list)
        self.total = defaultdict(Counter)
        self.hosts = []
        self.updates = defaultdict(list)

    def segment(self, records, segment):
        """A slot number can recur in another window. Keep the microbatch ID too."""
        planned = {}
        consumed = {}
        state = {}
        host = None
        for r in records:
            kind = r["section"]
            if kind == "host":
                if host or r["affinity"] != 64:
                    raise ValueError("unexpected producer host")
                host = r["instruction_set"]
            elif kind == "attempt":
                key = r["gid"], r["slot"]
                signature = r["group"], role(r), r["classes"], r["rows"], r["width"]
                if key in planned:
                    raise ValueError("attempt after a slot was filled")
                if r["attempt"] == 0 and key not in state:
                    state[key] = (signature, 0, 0.0)
                prev, refusals, prior = state.get(key, (None, None, None))
                cpu = r["cpu"]
                if (
                    signature != prev
                    or r["attempt"] != refusals
                    or r["status"] not in ("accepted", "refused")
                    or not 0 <= cpu < math.inf
                ):
                    raise ValueError("invalid proposal sequence")
                if r["status"] == "accepted":
                    planned[key] = (r["rows"], r["width"])
                    state[key] = (signature, refusals, prior, cpu + prior)
                else:
                    state[key] = (signature, refusals + 1, prior + cpu)
            elif kind == "update":
                if r["count"] != len(r["slots"]) or not 0 <= r["input_s"] < math.inf:
                    raise ValueError("unmatched input count")
                self.updates[segment["stage"]].append((r["count"], r["input_s"]))
                for slot in r["slots"]:
                    key = r["gid"], slot
                    if key in consumed:
                        raise ValueError("repeated training input")
                    consumed[key] = (r["rows"], r["width"])
        count = int(segment["tables"])
        if (
            not host
            or count < 1
            or count != len(state)
            or len(planned) != count
            or planned != consumed
            or sum(v[1] for v in state.values()) != int(segment["refused"])
            or int(segment["end"]) - int(segment["start"]) != count
        ):
            raise ValueError("producer and learner slot histories differ")
        stage = segment["stage"]
        seconds = 0.0
        for sig, refused, rejected, cpu in state.values():
            self.by_role[stage, sig[1]].append((cpu, refused, rejected))
            agg = self.total[stage, sig[0]]
            agg["accepted"] += 1
            agg["refused"] += refused
            agg["cpu_s"] += cpu
            agg["refused_cpu_s"] += rejected
            seconds += cpu
        self.hosts.append(
            dict(
                stage=stage,
                isa=host,
                start=int(segment["start"]),
                end=int(segment["end"]),
                tables=count,
                mean_cells=sum(n * f for n, f in consumed.values()) / count,
                cpu_s=seconds,
                tps=float(segment["tps"]),
                wait_fraction=float(segment["wait_fraction"]),
                active_mfu=float(segment["active_mfu"]),
            )
        )

    def exposure(self, windows, timings):
        """Remove only the final queued wait per window. Leave all transfer and model time."""
        if list(self.updates) != [h["stage"] for h in timings]:
            raise ValueError("unmatched wait history")
        result = []
        for h in timings:
            stage = h["stage"]
            rows = self.updates[stage]
            parts = [w for w in windows if w["stage"] == stage]
            pos = tables = 0
            last = 0.0
            for w in parts:
                n = int(w["batches"])
                group = rows[pos : pos + n]
                count = sum(x for x, _ in group)
                if n < 1 or len(group) != n or count != int(w["tables"]):
                    raise ValueError("changed window layout")
                last += group[-1][1]
                pos += n
                tables += count
            queued = sum(v for _, v in rows)
            wait = float(h["wait_s"])
            active = float(h["active_s"])
            if (
                len(rows) != pos
                or pos != int(h["microbatches"])
                or tables != int(h["tables"])
                or not math.isclose(queued, float(h["queue_s"]), abs_tol=1e-8)
                or not 0 <= last <= queued <= wait < active < math.inf
            ):
                raise ValueError("changed learner wait measurements")
            result.append(
                dict(
                    stage=stage,
                    windows=len(parts),
                    last_s=last,
                    queue_s=queued,
                    no_final_wait=(wait - last) / (active - last),
                    to_limit_s=max(0.0, (wait - 0.05 * active) / 0.95),
                )
            )
        return result

    def report(self, producers):
        """Reconcile against the previously sealed source-group totals."""
        if len(producers) != len(self.total):
            raise ValueError("incomplete producer totals")
        remaining = dict(self.total)
        for r in producers:
            counts = remaining.pop((r["stage"], r["group"]), None)
            if not counts or any(
                not math.isclose(x, float(r[k]), rel_tol=1e-9, abs_tol=1e-7)
                for k, x in counts.items()
            ):
                raise ValueError("changed producer totals")
        result = []
        for (stage, source_role), items in sorted(self.by_role.items()):
            seconds = sorted(x for x, _, _ in items)
            n = len(items)
            accepted = sum(q["accepted"] for (s, _), q in self.total.items() if s == stage)
            clock = sum(q["cpu_s"] for (s, _), q in self.total.items() if s == stage)
            if not clock > 0:
                raise ValueError("missing producer clock")
            result.append(
                dict(
                    stage=stage,
                    role=source_role,
                    accepted=n,
                    share=n / accepted,
                    refused=sum(y for _, y, _ in items),
                    cpu_s=sum(seconds),
                    cpu_fraction=sum(seconds) / clock,
                    refused_cpu_s=sum(z for _, _, z in items),
                    median_s=median(seconds),
                    p99_s=seconds[math.ceil(0.99 * n) - 1],
                    max_refusals=max(y for _, y, _ in items),
                )
            )
        return result, self.hosts


def recount(root, attempts, segments, producers, windows, timings, *, mix):
    events = Census()
    successful = [job for job in attempts if not int(job["exit_code"])]
    for job, segment in zip(successful, segments, strict=True):
        events.segment(mix.observe(segment["stage"], source(root, job, segment)), segment)
    return (*events.report(producers), events.exposure(windows, timings))


def ramp_phases(hosts, windows, workers):
    """What does pooling all of Stage A hide about the different batch limits?"""
    if type(workers) is not int or workers <= 0:
        raise ValueError("invalid number of producers")

    def phases(records):
        start = 0
        groups = defaultdict(list)
        for row in records:
            if row["stage"] != "A":
                continue
            end = int(row["end"])
            if not (
                int(row["start"]) == start < end <= 900_000 and end - start == int(row["tables"])
            ):
                raise ValueError("broken phase order")
            boundary = next(limit for limit in limits if start < limit)
            if end > boundary:
                raise ValueError("record spans more than one batch policy")
            groups[boundary].append(row)
            start = end
        if start != 900_000:
            raise ValueError("incomplete rising stage A")
        return groups

    limits = {250_000: 160, 490_000: 256, 730_000: 512, 900_000: None}
    costs = phases(hosts)
    clocks = phases(windows)
    result = []
    start = 0
    for end, cap in limits.items():
        count = end - start
        rows = clocks[end]
        if any(
            not (
                0 <= float(w["wait_fraction"]) < 1
                and 0 <= float(w["fill_fraction"]) <= 1
                and int(w["batches"]) > 0
                and 0 < float(w["active_s"]) < math.inf
            )
            for w in rows
        ):
            raise ValueError("invalid learner window")
        seconds = sum(float(r["cpu_s"]) for r in costs[end])
        active = sum(float(w["active_s"]) for w in rows)
        wait = sum(float(w["active_s"]) * float(w["wait_fraction"]) for w in rows)
        fill = sum(float(w["fill_fraction"]) * int(w["batches"]) for w in rows)
        if not (0 < seconds < math.inf and 0 <= wait < active < math.inf):
            raise ValueError("invalid phase duration")
        result.append(
            dict(
                start=start,
                end=end,
                cap=cap,
                rows=sum(int(w["tables"]) * float(w["mean_rows"]) for w in rows) / count,
                width=sum(int(w["tables"]) * float(w["mean_width"]) for w in rows) / count,
                fill=fill / sum(int(w["batches"]) for w in rows),
                wait_s=wait,
                wait_fraction=wait / active,
                learner=count / (active - wait),
                capacity=count * workers / seconds,
            )
        )
        start = end
    total = sum(r["wait_s"] for r in result)
    return [dict(r, share_of_wait=r["wait_s"] / total if total else 0.0) for r in result]
