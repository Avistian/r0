"""Build a public aggregate report from private signed-off rehearsal receipts, offline."""

import argparse
import csv
import json
import math
import tempfile
from decimal import Decimal
from pathlib import Path

from graph_supply import on_track, review_rules

from . import budget, curve, delivery, history, paired, plan, requirements, roc, timings, transfer


def failures(h):
    if not (
        0 <= h["wait_fraction"] <= 1
        and 0 <= h["queue_s"] < math.inf
        and 0 <= h["active_mfu"] <= 1
        and 0 < h["max_allocated_gib"] < math.inf
    ):
        raise ValueError("invalid device measurements")
    return [
        name
        for name, flag in (
            ("queue_stall", h["queue_s"] > 0),
            ("wait", h["wait_fraction"] >= 0.05),
            ("mfu", h["active_mfu"] < 0.3),
            ("underfill", h["max_allocated_gib"] < 65),
            ("peak", h["max_allocated_gib"] > 72),
        )
        if flag
    ]


def decision(stages, *, complete):
    if complete and [r["stage"] for r in stages] != list("ABC"):
        raise ValueError("incomplete qualification")
    reasons = {s["stage"]: failures(s["hardware"]) for s in stages}
    return dict(
        curve="COMPLETE" if complete else "PARTIAL",
        production="HOLD" if any(reasons.values()) else "UNQUALIFIED",
        failures=reasons,
    )


def emit(folder, name, rows):
    rows = list(rows)
    if not rows:
        raise ValueError(f"empty {name} series")
    with (folder / (name + ".csv")).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        for row in rows:
            if row.keys() != rows[0].keys():
                raise ValueError("inconsistent table fields")
            writer.writerow(row)


def select(root, ledgers, through):
    records = []
    for row, receipt in delivery.sealed(root, ledgers):
        records.append((row, receipt))
        if row["packet"]["job"] == through:
            break
    else:
        if through is not None:
            raise ValueError("unrecognized report endpoint")
    return records


def cost(row, receipt):
    p = row["packet"]
    stage = p["stage"]
    charge = budget.rate(p["cores"]) * Decimal(str(receipt["seconds"]))
    return dict(
        job=p["job"],
        stage=stage,
        requested=p["tables"],
        delivered=p["tables"] if receipt["exit_code"] == 0 else 0,
        exit_code=receipt["exit_code"],
        reserved_usd=row["usd"],
        worker_seconds=receipt["seconds"],
        worker_modeled_usd=str(charge),
        utc=row["utc"],
        cores=p["cores"],
        timeout=p["timeout"],
        app=receipt["app"],
        revision=p["revision"],
        source=p["source"],
    )


def inventory(s, h):
    if s["optimizer_steps"] != sum(h["steps"].values()):
        raise ValueError("inconsistent optimizer total")
    return dict(
        stage=s["stage"],
        tables=s["hardware"]["tables"],
        fits=s["fits"],
        additional=s["additional"],
        equal=s["equal"],
        **{"draws_" + str(i): s["draws"].get(str(i), 0) for i in range(1, 5)},
        **s["tasks"],
        categorical=s["categorical"],
        refused=s["refusals"],
        speculative=s["service"].get("speculative", 0),
        over_4096=s["over_4096"],
        over_25000=s["over_25000"],
        width_512=s["width_512"],
        classification_steps=h["steps"]["classification"],
        regression_steps=h["steps"]["regression"],
        loss_spikes=s["loss_spikes"],
        grad_spikes=s["grad_spikes"],
        max_gradient=s["max_gradient"],
        max_loss=s["max_loss"],
    )


def summarize(results, costs, series, *, complete):
    total = sum(r["tables"] for r in series)
    if total != sum(c["delivered"] for c in costs):
        raise ValueError("delivery and invoice counts disagree")
    return dict(
        **decision(results, complete=complete),
        tables=total,
        fits=sum(r["fits"] for r in series),
        additional=sum(r["additional"] for r in series),
        equal=sum(r["equal"] for r in series),
        refusals=sum(r["refused"] for r in series),
        steps=sum(r["classification_steps"] + r["regression_steps"] for r in series),
        reserved_usd=str(sum(Decimal(c["reserved_usd"]) for c in costs)),
        worker_modeled_usd=str(sum(Decimal(c["worker_modeled_usd"]) for c in costs)),
        billed_usd="NOT_SETTLED",
        version=plan.VERSION,
    )


def reference(points, ranks):
    """Join validated observations. Never project a score onto another run's clock."""
    schedule = curve.points()
    if len(points) != len(schedule) or len(ranks) != len(schedule):
        raise ValueError("incomplete on-track reference")
    records = []
    for p, r, expected in zip(points, ranks, schedule, strict=True):
        stage, cursor, _ = expected
        if (
            (p["stage"], p["stage_tables"], p["tables"]) != expected
            or p["context_cap"] != review_rules.CAPS["A"]
            or any(p[key] != r[key] for key in ("tables", "stage", "snapshot_sha256"))
        ):
            raise ValueError("unmatched on-track reference")
        target = plan.COUNTS["ABC".index(stage)]
        records.append(
            dict(
                **p,
                stage_target=target,
                stage_fraction=cursor / target,
                panel_sha256=review_rules.PANELS["A"],
                binary_auc=r["binary_auc"],
                multiclass_auc=r["multiclass_auc"],
            )
        )
    return records


def build(root, ledgers, folder, *, through=None):
    complete = through is None
    records = select(root, ledgers, through)
    costs = [cost(r, t) for r, t in records]
    packets = delivery.census(root, records, complete=complete)
    points, history_rows = history.read(root, folder / "curve.csv", complete=complete)
    jobs = delivery.recheck(root, packets)
    stages = []
    for h in history_rows:
        s = h["stage"]
        items = [j for j in jobs if j["stage"] == s]
        stages.append(timings.stage(root, items))
        print(f"reviewed={s} segments={len(items)} tables={items[-1]['end']}", flush=True)
    series = [inventory(s, h) for s, h in zip(stages, history_rows, strict=True)]
    summary = summarize(stages, costs, series, complete=complete)
    if points[-1]["updates"] != summary["steps"] or points[-1]["tables"] != summary["tables"]:
        raise ValueError("different clocks in curve and input records")
    emit(folder, "curve", points)
    ranks = roc.collect(root, points, complete=complete)
    if ranks:
        emit(folder, "ranking", ranks)
    if complete:
        emit(folder, "reference", reference(points, ranks))
        emit(folder, "requirements", requirements.project_run(stages))
        if all(
            (curve.location(root, s, plan.COUNTS["ABC".index(s)]) / (k + ".json")).is_file()
            for s, k in transfer.EXTRA
        ):
            emit(folder, "transfer", transfer.build(root))
    if complete and (root / "paired").exists():
        by_total = {p["tables"]: p for p in points}
        samples = {n: paired.capture(root, None, by_total[n]) for n in paired.ANCHORS}
        emit(folder, "paired", paired.compare(by_total, samples))
    emit(folder, "inventory", series)
    emit(folder, "windows", (row for s in stages for row in s["windows"]))
    emit(folder, "dimensions", (s["dimensions"] for s in stages))
    emit(folder, "shapes", (row for s in stages for row in s["cells"]))
    emit(folder, "attempts", costs)
    emit(
        folder,
        "timings",
        (
            dict(
                stage=r["stage"],
                **r["hardware"],
                workers=r["workers"],
                sampled_host_gib=r["max_host_gib"],
                startup_s=r["startup_s"],
                **r["ideal_supply"],
            )
            for r in stages
        ),
    )
    emit(
        folder,
        "segments",
        (
            dict(
                job=j["job"],
                stage=j["stage"],
                start=j["start"],
                end=j["end"],
                seconds=j["seconds"],
                fits=j["counts"]["fits"],
                additional=j["counts"]["additional"],
                equal=j["counts"]["equal"],
                refused=j["refusals"],
                **j["hardware"],
            )
            for j in jobs
        ),
    )
    emit(
        folder,
        "qualification",
        (dict(stage=r["stage"], **q) for r in stages for q in r["qualification"]),
    )
    emit(folder, "training", (item for r in history_rows for item in r["training"]))
    emit(folder, "synthetic", (item for r in history_rows for item in r["checks"]))
    emit(folder, "synthetic_sizes", (item for r in history_rows for item in r["synthetic_sizes"]))
    emit(folder, "reviews", (item for r in history_rows for item in r["reviews"]))
    if budget.RISING:
        emit(
            folder, "bounded", (dict(job=j["job"], stage=j["stage"], **j["targets"]) for j in jobs)
        )
    emit(folder, "targets", (dict(stage=r["stage"], **r["tails"]) for r in history_rows))
    emit(
        folder,
        "producers",
        (
            dict(
                stage=s["stage"],
                group=k,
                **{
                    name: r.get(name, 0)
                    for name in (
                        "accepted",
                        "refused",
                        "cpu_s",
                        "refused_cpu_s",
                        "worker_s",
                        "refused_wall_s",
                    )
                },
            )
            for s in stages
            for k, r in sorted(s["service"]["by_group"].items())
        ),
    )
    emit(
        folder,
        "refusals",
        (
            dict(stage=s["stage"], reason=k, refused=v, cpu_s=s["service"]["reason_cpu"][k])
            for s in stages
            for k, v in sorted(s["service"]["reasons"].items())
        ),
    )
    summary["files"] = {p.name: on_track.file_digest(p) for p in sorted(folder.glob("*.csv"))}
    (folder / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--ledgers", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--through", help="Limit to this latest downloaded job and label the output partial"
    )
    a = parser.parse_args()
    if a.out.exists():
        raise ValueError("choose a fresh report directory")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=a.out.parent) as temp:
        dest = Path(temp) / "report"
        dest.mkdir()
        summary = build(a.root, a.ledgers, dest, through=a.through)
        dest.rename(a.out)
    print(json.dumps({k: v for k, v in summary.items() if k != "files"}))


if __name__ == "__main__":
    main()
