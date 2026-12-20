"""Audit one continuous learner interval across separately addressed windows."""

import math
from collections import Counter
from dataclasses import asdict

from graph_supply import (
    campaign,
    demand,
    equal,
    forest,
    gpu_budget,
    graph,
    input_replay,
    observation,
    relay,
    routing,
    variable_pool,
)
from graph_supply import (
    variable as sampler,
)

from . import delivery, variable
from .clocks import check, close, device_span, verify_wait


def observations(source, accepted, attempts):
    """Charge all failed presentations without counting them as learner inputs."""
    if source.recipe != observation.RECIPE:
        check(not any("observation" in r for r in attempts), "unexpected masked proposal")
        return {}
    from .soak import check_routing, mask_census

    for r in attempts:
        check_routing(r)

    check(
        all(r.get("filter_version") == forest.VERSION for r in accepted.values()),
        "wrong observation filter",
    )
    census = mask_census(accepted, attempts)
    return dict(
        prior_missing=sum(r["prior_missing"] or 0 for r in census),
        random_masks=sum(r["random"] for r in census),
        conditional_masks=sum(r["conditional"] for r in census),
        refused_after_mask=sum(r["refused_after_mask"] for r in census),
    )


def policies(source, attempts, extras):
    """Audit the prospective profiles separately from historical measurements."""
    from .soak import check_routing

    early = isinstance(source, variable_pool.Screened)
    if not early and not isinstance(source, variable_pool.BalancedTall):
        return {}
    if not early:
        check(not extras, "graph-only speculation")
    counts = Counter()
    for r in attempts + extras:
        check_routing(r)
        if r.get("oob") is not None or r["status"] == "accepted":
            check(r.get("filter_version") == forest.VERSION, "proposal filter version")
        if r["status"] == "accepted" and (r["group"] == "nine-wide" or "cutoff" in r):
            fit = min(4096, demand.context_size(r["rows"]))
            check(
                r.get("routing_rows") == min(2048, 2 * fit // 3)
                and r.get("signal_version") == forest.SIGNAL_VERSION
                and type(r.get("signal")) in (float, int)
                and math.isfinite(r["signal"]),
                "routing evidence",
            )
        if early:
            outcome = variable.screen_outcome(r)
            counts[outcome] += 1
            counts["checked"] += r["raw_status"] == "accepted" and r["classes"] in (0, 2)
            if outcome == "simple":
                check(
                    type(r.get("confirmation")) is bool
                    and type(r.get("shuffled")) in (float, int)
                    and -1 <= r["shuffled"] <= 1,
                    "screen confirmation",
                )
        else:
            check(
                r["group"] != "equal"
                and all(k not in r for k in ("part", "origin", "observation", "quality_version")),
                "fresh graph-only supply",
            )
    if not early:
        return {}
    return {f"screen_{k}": counts[k] for k in ("checked", "simple", "two_level")}


def windows(series, events):
    """Use global group numbers to replay admission and optimizer inputs per segment."""
    replay = series.replay(events["grant"] + events["update"])
    by_window = [[] for _ in series.cases]
    extras = [[] for _ in series.cases]
    for name, dest in (("attempt", by_window), ("extra-attempt", extras)):
        for r in events[name]:
            i = series.index(r["gid"])
            base = series.ends[i - 1] if i else 0
            dest[i].append(dict(r, gid=r["gid"] - base))
    start = delivery._one(events, "cold")["start"]
    base = 0
    for i, source in enumerate(series.cases):
        end = series.ends[i]
        a, x = by_window[i], extras[i]
        tape = replay.windows[i]
        overflow = campaign.verify(source, tape.grants, a + x)
        accepted, stock = variable.inventory(source, series.groups[base:end], a, overflow=overflow)
        extra = variable.extras(
            source, accepted, x, Counter(r["status"] for r in x), overflow=overflow
        )
        updates = events["update"][base:end]
        for r in updates:
            check(
                r["addresses"] == [accepted[s]["address"] for s in series.groups[r["gid"]].slots],
                "wrong window or address",
            )
        ready = events["buffer"][base]["ready"]
        nxt = [j for j in events["buffer"][end - 1]["ready"] if series.index(j) > i]
        seconds = updates[-1]["finished"] - start
        check(seconds > 0, "window clock")
        wait = sum(r["wait_s"] for r in updates)
        yield dict(
            window=i,
            seed=source.seed,
            offset=source.offset,
            recipe=source.recipe,
            tables=source.count,
            groups=len(updates),
            steps=sum(r["stepped"] for r in updates),
            **stock,
            **observations(source, accepted, a),
            **policies(source, a, x),
            **extra,
            refused=len(a) - source.count,
            grant_pages=len(tape.grants),
            ready_at_dispatch=sum(
                len(series.groups[j].slots) for j in ready if series.index(j) == i
            ),
            next_ready_before_last=sum(len(series.groups[j].slots) for j in nxt),
            seconds=seconds,
            tables_s=source.count / seconds,
            first_wait_s=updates[0]["wait_s"],
            wait_pct=100 * wait / seconds,
            cpu_s=sum(r["cpu"] for r in a),
            proposal_wall_s=sum(r["wall"] for r in a + x),
        )
        start = updates[-1]["finished"]
        base = end


def results(events, packet, *, phase="linked"):
    check(phase in gpu_budget.CHAINS, "unexpected series")
    sources = variable_pool.cases(phase)
    spec = sources[0]
    series = relay.Series(sources)
    cfg = delivery._one(events, "case")
    check(
        cfg["sources"] == [asdict(c) for c in sources]
        and all(cfg[k] == v for k, v in asdict(spec).items())
        and cfg["schedule"] == sampler.VERSION
        and cfg["graph_version"] == graph.VERSION
        and cfg["equal_version"] == equal.VERSION
        and cfg["input_version"] == input_replay.VERSION
        and cfg["routing_version"] == routing.VERSION
        and cfg["counter"] == demand.BATCH_COUNTER,
        "linked conditions",
    )
    if spec.recipe == observation.RECIPE:
        check(
            cfg.get("observation_version") == observation.VERSION
            and cfg.get("filter_version") == forest.VERSION
            and cfg.get("signal_version") == forest.SIGNAL_VERSION,
            "masked source versions",
        )
    if phase in gpu_budget.SCHEDULE:
        check(
            cfg.get("filter_version") == forest.VERSION
            and cfg.get("signal_version") == forest.SIGNAL_VERSION
            and cfg.get("batch_version") == spec.batch_version
            and cfg.get("balance_version") == getattr(spec, "balance_version", None)
            and cfg.get("recorded_spans") is True,
            "schedule versions",
        )
    stats = delivery._one(events, "live")
    updates = events["update"]
    cold = delivery._one(events, "cold")
    check(
        stats["status"] == "complete"
        and not events["failure"]
        and not events["pending-attempt"]
        and stats["tables"] == series.total
        and len(series.groups) == len(updates) == cold["groups"]
        and stats["outcomes"] == Counter(r["status"] for r in events["attempt"])
        and stats["extra"] == Counter(r["status"] for r in events["extra-attempt"]),
        "linked attempts",
    )
    verify_wait(cold["start"], updates, stats)
    variable.buffer(spec, series.groups, events, stats)
    counts = variable.training(series, updates, stats["steps"])
    rows = list(windows(series, events))
    work = variable.efficiency(cfg, stats, counts["flops"], counts["scheduled"])
    duration = stats["seconds"]
    check(
        close(stats["tables_per_second"], series.total / duration)
        and stats["peak_gib"] == max(r["peak_gib"] for r in updates)
        and close(stats["cold_s"], cold["seconds"])
        and close(sum(r["seconds"] for r in rows), duration)
        and duration + cold["seconds"] <= stats["wall_s"] <= packet["wall_s"],
        "linked training clock",
    )
    options = gpu_budget.resources(phase)
    samples = events["host-memory"]
    check(
        samples
        and samples[0]["step"] == 0
        and samples[-1]["step"] == len(updates)
        and all(
            r["limit"] == options["memory"][1] * 2**20 and r["processes"] == spec.workers + 2
            for r in samples
        ),
        "missing or inconsistent memory samples",
    )
    usage = [r["current"] for r in samples if r["current"] is not None]
    peaks = [r["peak"] for r in samples if r["peak"] is not None]
    summary = dict(
        host_samples=len(samples),
        **device_span(
            updates, duration, required=phase == "masked" or cfg.get("recorded_spans", False)
        ),
        bound_observed=all(r["bound_matches"] for r in samples),
        sampled_host_gib=max(usage) / 2**30 if usage else None,
        cgroup_peak_gib=max(peaks) / 2**30 if peaks else None,
        phase=phase,
        stage=spec.stage,
        recipe=spec.recipe,
        workers=spec.workers,
        cores=options["cpu"][1],
        memory_gib=options["memory"][1] // 1024,
        windows=len(sources),
        peak_in_flight=stats["peak_in_flight"],
        peak_ready_tables=stats["peak_ready_tables"],
        full_copy_s=stats["full_copy_s"],
        max_uses=max(r["max_uses"] for r in rows),
        cells=counts["cells"],
        **work,
        cold_s=cold["seconds"],
        seconds=duration,
        tables_s=series.total / duration,
        wait_pct=100 * stats["wait_fraction"],
        peak_gib=stats["peak_gib"],
        wall_s=stats["wall_s"],
        packet_s=packet["wall_s"],
        peak_worker_kib=stats["peak_worker_kib"],
    )
    for k in (
        "tables",
        "groups",
        "steps",
        "equal",
        "distinct_graphs",
        "reused",
        "extra_accepted",
        "extra_refused",
        "refused",
        "grant_pages",
        "proposal_wall_s",
        "cpu_s",
        "extra_cpu_s",
    ):
        summary[k] = sum(r[k] for r in rows)
    if spec.recipe == observation.RECIPE:
        for k in ("prior_missing", "random_masks", "conditional_masks", "refused_after_mask"):
            summary[k] = sum(r[k] for r in rows)
    if isinstance(spec, variable_pool.Screened):
        for k in ("screen_checked", "screen_simple", "screen_two_level"):
            summary[k] = sum(r[k] for r in rows)
    # Includes every proposal, even those superseded by an earlier admission.
    summary["supply_ceiling_tables_s"] = spec.workers * series.total / summary["proposal_wall_s"]
    return {f"{phase}-summary": [summary], f"{phase}-windows": rows}
