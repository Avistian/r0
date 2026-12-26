"""Reconcile committed batches against generator receipts, not requested counts."""

import gzip
import json
import math
from collections import Counter
from functools import partial
from pathlib import Path

from graph_supply import campaign, checkpoint_store, demand, event_journal, on_track

from . import budget, content, plan


def lineage(r):
    addr = r["address"]
    origin = r.get("origin", addr)
    part = r.get("part", 0)
    if type(part) is not int or not (
        part == 0
        and origin == addr
        or 1 <= part <= 3
        and origin < addr
        and r["group"] == "typed"
        and r["classes"] == 2
    ):
        raise ValueError("invalid graph lineage")
    return addr, origin, part


def hardware(records, flops):
    """Use cumulative durations, never average per-batch percentages."""
    model = sum(r["model_s"] for r in records)
    for r in records:
        if not (
            0 < r["model_s"] <= r["train_s"]
            and 0 <= r["input_s"] <= r["wait_s"]
            and math.isclose(r["wait_s"], r["input_s"] + r["transfer_s"], abs_tol=1e-6)
        ):
            raise ValueError("inconsistent time boundaries")
    total = sum(r["count"] for r in records)
    waits = sum(r["wait_s"] for r in records)
    available = waits + model
    stalls = sorted(r["input_s"] for r in records)

    def pct(field, p):
        samples = sorted(r[field] for r in records)
        return samples[math.ceil(p * len(samples)) - 1]

    return dict(
        tables=total,
        microbatches=len(records),
        model_s=model,
        wait_s=waits,
        queue_s=sum(stalls),
        wait_fraction=waits / available,
        input_fraction=sum(stalls) / available,
        input_p100_s=max(stalls),
        input_p95_s=pct("input_s", 0.95),
        input_over_100ms=sum(x >= 0.1 for x in stalls),
        input_over_1s=sum(x >= 1 for x in stalls),
        max_allocated_gib=pct("peak_gib", 1),
        median_allocated_gib=pct("peak_gib", 0.5),
        p95_allocated_gib=pct("peak_gib", 0.95),
        max_reserved_gib=pct("reserved_gib", 1),
        compute_mfu=flops / demand.PEAK / model,
        active_mfu=flops / demand.PEAK / available,
        tps=total / available,
        flops=flops,
    )


def stored(directory):
    receipt = json.loads((directory / "result.json").read_bytes())
    packet = json.loads((directory / "reservation.json").read_bytes())["packet"]
    if directory.name != packet["job"] or receipt["exit_code"] != 0:
        raise ValueError("incomplete segment")
    journal = (
        ("events.jsonl.gz", "handoff.json") if budget.main_packet(packet) else ("events.jsonl",)
    )
    for name in ("metrics.json", "trace.jsonl.gz", *journal):
        if receipt["files"][directory.name + "/" + name] != on_track.file_digest(directory / name):
            raise ValueError("changed segment file")
    return packet, receipt


def trace(path, series, census=None):
    """Keep accepted rows, all refusal counts and the data path for each microbatch."""
    accepted = {}
    refused = Counter()
    records = []
    extra = Counter()
    host = []
    detail = []
    with gzip.open(path, "rt") as f:
        for line in f:
            r = json.loads(line)
            section = r["section"]
            if census is not None:
                census.observe(r)
            elif "focus" in r or r.get("reason") == "adaptive_redraw":
                raise ValueError("unapproved adaptive generation")
            if section == "attempt":
                if r["status"] == "refused":
                    refused[r["reason"]] += 1
                    continue
                addr, origin, part = lineage(r)
                if r["status"] != "accepted" or addr in accepted:
                    raise ValueError("unexpected generator outcome")
                g = series.groups[r["gid"]]
                c = series.cases[series.index(r["gid"])]
                if (r["group"], r["classes"], r.get("balance")) != c.role(r["slot"]) or (
                    r["rows"],
                    r["width"],
                ) != (g.rows, g.width):
                    raise ValueError("generator role or shape mismatch")
                accepted[addr] = dict(
                    address=addr,
                    attempt=r["attempt"],
                    slot=r["slot"],
                    gid=r["gid"],
                    group=r["group"],
                    origin=origin,
                    part=part,
                    classes=r["classes"],
                    categories=r["categories"],
                )
            elif section == "extra-attempt":
                extra[r["status"]] += 1
            elif section == "update":
                records.append(r)
            elif section == "host-memory":
                host.append(r)
            elif section in ("qualification", "cold", "dispatch", "device", "host"):
                detail.append(r)
    return accepted, refused, extra, records, host, detail


def once(seen, accepted):
    if not seen.isdisjoint(accepted):
        raise ValueError("repeated generator address between segments")
    for item in accepted.values():
        if item["part"]:
            initial = accepted.get(item["origin"])
            if (
                not initial
                or initial["part"] != 0
                or initial["classes"] != 2
                or initial["group"] != "typed"
                or initial["gid"] != item["gid"]
            ):
                raise ValueError("graph sibling outside its original binary microbatch")
    seen.update(accepted)


def verify_addresses(series, first, accepted, grants):
    """Prove disjoint graph addresses without retaining 50M prior records.

    Each successive window owns its own half-open interval of addresses.
    No accepted draw can come from an earlier interval, even on overflow.
    """
    ledgers = series.ledgers(None, grants, True)
    for case in series.cases:
        if case.offset != campaign.window_start(first, case.count):
            raise ValueError("wrong generator address interval")
        first += case.count
    for addr, row in accepted.items():
        i = series.index(row["gid"])
        case = series.cases[i]
        if (
            campaign.address(case.offset, case.count, row["slot"], row["attempt"], ledgers[i].grant)
            != addr
        ):
            raise ValueError("generator address outside its recorded assignment")


def verify(directory, stage_root, *, seen=None):
    packet, receipt = stored(directory)
    stage, cur = packet["stage"], packet["cursor"]
    state = checkpoint_store._load(stage_root, previous=False)
    if state["cursor"] < cur + packet["tables"]:
        raise ValueError("incomplete segment checkpoint")
    recipe = plan
    verify_attention = None
    if budget.main_packet(packet):
        from pretrain import score_guard
        from pretrain.engine import Campaign

        recipe = Campaign(packet["campaign"])
        recipe.check_resume(stage, state)
        if score_guard.required(packet):
            verify_attention = partial(
                score_guard.audit,
                columns=score_guard.columns_required(packet),
                centered=score_guard.center_required(packet),
            )
    series = recipe.chain(stage, cur, packet["windows"], packet["cores"])
    if series.total != packet["tables"]:
        raise ValueError("unexpected segment table count")
    expected = event_journal.replay(stage_root, state["journal"], cur, series)
    census = None
    if "adaptive" in packet:
        from graph_supply import adaptive_audit, adaptive_draws

        census = adaptive_audit.Census(adaptive_draws.attach(packet, series))
    accepted, refused, extra, records, host, detail = trace(
        directory / "trace.jsonl.gz", series, census
    )
    if recipe.PRODUCTION:
        verify_addresses(series, packet["first"], accepted, expected.grants)
    metrics = json.loads((directory / "metrics.json").read_bytes())
    flops = 0
    addresses = []
    sources = Counter()
    heads = Counter()
    tasks = Counter()
    shape = Counter()
    categorical = 0
    for i, r in enumerate(records):
        gid = r["gid"]
        g = series.groups[gid]
        c = series.cases[series.index(gid)]
        if "pressure" in packet.get("adaptive", {}) and (
            gid not in expected.table_losses or r.get("table_loss") != expected.table_losses[gid]
        ):
            raise ValueError("different per-table loss receipts")
        if (
            gid != expected.order[i]
            or r["input_sha256"] != expected.expected(gid)
            or not r["pinned"]
            or tuple(r["slots"]) != g.slots
            or (r["count"], r["rows"], r["width"]) != (len(g.slots), g.rows, g.width)
            or not math.isfinite(r["loss"])
        ):
            raise ValueError("learner order or content mismatch")
        if r["stepped"]:
            if not math.isfinite(r["grad_norm"]):
                raise ValueError("nonfinite gradient norm")
            heads["classification" if r["classification"] else "regression"] += 1
        flops += 3 * demand.batch_forward_flops(
            g.rows,
            g.width,
            demand.context_size(g.rows),
            r["classification"],
            len(g.slots),
            c.schedule(g).balanced().options()["schedule"],
            profile=recipe.PROFILE,
        )
        for a, slot in zip(r["addresses"], g.slots, strict=True):
            info = accepted[a]
            if (
                info["gid"] != gid
                or info["slot"] != slot
                or bool(info["classes"]) != r["classification"]
            ):
                raise ValueError("input consumed in a different batch")
            addresses.append(a)
            sources[info["group"]] += 1
            categorical += int(info["categories"] > 0)
            tasks[{0: "regression", 2: "binary"}.get(info["classes"], "multiclass")] += 1
            shape["over_4096"] += int(g.rows > 4096)
            shape["over_25000"] += int(g.rows > 25000)
            shape["width_512"] += int(g.width == 512)
    if (
        len(addresses) != series.total
        or set(addresses) != accepted.keys()
        or flops != metrics["training"]["flops"]
    ):
        raise ValueError("incomplete input evidence")
    counts = content.count(accepted[a] for a in addresses)
    once(set() if seen is None else seen, accepted)
    if (
        len(expected.order) != len(records)
        or any(json.loads(json.dumps(v)) != metrics[k] for k, v in counts.items())
        or metrics["feeder"]["outcomes"].get("refused", 0) != sum(refused.values())
        or sources["equal"] != (series.total // 200 * 13 if stage == "A" else 0)
    ):
        raise ValueError("wrong generator census")
    checks = {}
    if verify_attention is not None:
        checks["attention"] = verify_attention(records, expected.qk_guards)
    elif getattr(expected, "qk_guards", None) or any("qk_guard" in r for r in records):
        raise ValueError("unexpected attention receipt")
    if census is not None:
        checks["adaptive"] = census.finish(expected.selections)
        if checks["adaptive"] != metrics["adaptive"]:
            raise ValueError("different adaptive optimizer counts")
    elif "adaptive" in metrics or getattr(expected, "selections", None):
        raise ValueError("unexpected adaptive metrics")
    if packet.get("arm") in ("rising", "pretrain"):
        from . import target_audit

        checks["targets"] = target_audit.segment(directory, packet, receipt["files"], records)
    if recipe.PRODUCTION:
        short = [r for r in records if r["rows"] <= 4096]
        if not short:
            raise ValueError("missing short-table input measurement")
        checks["short_wait"] = sum(r["wait_s"] for r in short) / sum(
            r["model_s"] + r["wait_s"] for r in short
        )
        checks["exact"] = sum(
            r["count"] for r in records if (r["rows"], r["width"]) == (60000, 512)
        )
    return dict(
        **checks,
        job=directory.name,
        stage=stage,
        start=cur,
        end=cur + series.total,
        app=receipt["app"],
        revision=packet["revision"],
        seconds=receipt["seconds"],
        counts=counts,
        sources=sources,
        tasks=tasks,
        shapes=shape,
        updates=heads,
        categorical=categorical,
        refusals=sum(refused.values()),
        reasons=refused.most_common(10),
        speculative=extra,
        hardware=hardware(records, flops),
        detail=detail,
        max_host_gib=max(
            ((r.get("peak") or r.get("current") or r.get("pss") or 0) for r in host), default=0
        )
        / 2**30,
    )


if __name__ == "__main__":
    import sys

    for arg in sys.argv[1:]:
        root = Path(arg)
        p, _ = stored(root)
        summary = verify(root, root.parent / p["stage"])
        on_track._commit(root / "audit.json", summary)
        print(
            json.dumps(
                {k: v for k, v in summary.items() if k not in ("detail", "reasons")},
                allow_nan=False,
            )
        )
