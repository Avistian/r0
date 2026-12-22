"""Turn small, aggregate rehearsal exports into one portable offline lesson."""

import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
TABLES = (
    "curve",
    "timings",
    "inventory",
    "dimensions",
    "shapes",
    "reviews",
    "synthetic",
    "synthetic_sizes",
    "training",
    "qualification",
    "targets",
    "producers",
    "attempts",
    "segments",
    "refusals",
)


def inline(obj):
    return json.dumps(obj, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")


def table(root, files, name):
    f = name + ".csv"
    data = (root / f).read_bytes()
    if hashlib.sha256(data).hexdigest() != files[f]:
        raise ValueError(f"{name} measurements changed")
    return list(csv.DictReader(io.StringIO(data.decode())))


def check(summary, points):
    if summary["tables"] != sum(summary[k] for k in ("fits", "additional", "equal")):
        raise ValueError("inconsistent table count")
    complete = summary["curve"] == "COMPLETE"
    expected = (
        81
        if summary.get("version")
        in {"rising-million-v1", "rising-million-v2", "rising-million-v3", "rising-million-v4"}
        else 36
    )
    values = [int(r["tables"]) for r in points]
    if (
        summary["curve"] not in ("COMPLETE", "PARTIAL")
        or len(values) < 2
        or values[0] != 0
        or values != sorted(set(values))
        or values[-1] != summary["tables"]
        or (complete and (len(points) != expected or values[-1] != 1_000_000))
    ):
        raise ValueError("missing reference points")
    if any(
        (int(p["context_cap"]), int(p["datasets"]), int(p["splits"]), int(p["queries"]))
        != (4096, 48, 2, 128)
        for p in points
    ):
        raise ValueError("unmatched development protocol")


def check_shapes(data):
    stages = [row["stage"] for row in data["inventory"]]
    cells = data["shapes"]
    keys = {(r["stage"], r["row_high"], r["width_high"]) for r in cells}
    if len(keys) != len(cells) or {r["stage"] for r in cells} != set(stages):
        raise ValueError("unmatched shape grid")
    for d, t, i in zip(data["dimensions"], data["timings"], data["inventory"], strict=True):
        group = [r for r in cells if r["stage"] == i["stage"]]
        if (
            d["stage"] != i["stage"]
            or t["stage"] != i["stage"]
            or sum(int(r["tables"]) for r in group) != int(i["tables"])
            or int(i["tables"]) != int(d["tables"])
            or sum(int(r["cells"]) for r in group) != int(d["cells"])
            or not math.isclose(sum(float(r["model_s"]) for r in group), float(t["model_s"]))
        ):
            raise ValueError("shape breakdown disagrees with training")


def add_ranks(curve, ranks, complete):
    by_key = {(p["stage"], p["tables"], p["snapshot_sha256"]): p for p in curve}
    seen = set()
    for r in ranks:
        key = (r["stage"], r["tables"], r["snapshot_sha256"])
        if key not in by_key or key in seen:
            raise ValueError("unmatched ranking point")
        seen.add(key)
        for task in ("binary", "multiclass"):
            k = task + "_auc"
            if not 0 <= float(r[k]) <= 1:
                raise ValueError("invalid ranking measurement")
            by_key[key][k] = r[k]
    if complete and len(seen) != len(curve):
        raise ValueError("missing ranking points")


def check_pairs(curve, records):
    points = {p["tables"]: p for p in curve}
    sizes = dict(binary=29, multiclass=7, regression=12, macro=48)
    seen = set()
    for r in records:
        a, b, task = key = r["start"], r["end"], r["task"]
        counts = [int(r[k]) for k in ("better", "tied", "worse")]
        delta, low, high = (float(r[k]) for k in ("delta", "lower", "upper"))
        if (
            a not in points
            or b not in points
            or int(a) >= int(b)
            or key in seen
            or min(counts) < 0
            or sum(counts) != int(r["datasets"])
            or sum(counts) != sizes.get(task)
            or not -math.inf < low <= high < math.inf
        ):
            raise ValueError("invalid paired comparison")
        seen.add(key)
        k = "relative_loss" if task == "macro" else task + "_relative_loss"
        measured = float(points[b][k]) - float(points[a][k])
        if not math.isclose(measured, delta, abs_tol=2e-6):
            raise ValueError("paired changes do not match the development curve")


def check_transfer(points, rows):
    """Check all additional cells against the exit weights and the common loss clock."""
    caps = {"A": 4096, "B": 10000, "C": 60000}
    cells = {(r["stage"], r["scope"]): r for r in rows}
    keys = {(s, k) for s in caps for k in caps}
    if len(rows) != 9 or keys != cells.keys():
        raise ValueError("incomplete transfer grid")
    last = {r["stage"]: r for r in points}
    for (stage, scope), r in cells.items():
        first = cells["A", scope]
        anchor = last[stage]
        if (
            r["weights"] != anchor["weights_sha256"]
            or r["panel"] != first["panel"]
            or int(r["context_cap"]) != caps[scope]
            or not math.isclose(
                float(cells[stage, "A"]["loss"]), float(anchor["relative_loss"]), abs_tol=1e-6
            )
            or not 0 <= float(r["loss"]) < math.inf
            or not 0 <= float(r["at_cap"]) < math.inf
            or float(r["vs_a_weights"]) != float(r["loss"]) - float(first["loss"])
            or float(r["at_cap_vs_a_weights"]) != float(r["at_cap"]) - float(first["at_cap"])
            or float(r["vs_4k_context"]) != float(r["loss"]) - float(cells[stage, "A"]["loss"])
        ):
            raise ValueError("different transfer grid")


def load(root):
    summary = json.loads((root / "summary.json").read_bytes())
    data = {name: table(root, summary["files"], name) for name in TABLES}
    check(summary, data["curve"])
    check_shapes(data)
    files = summary["files"]
    data["ranking"] = table(root, files, "ranking") if "ranking.csv" in files else []
    add_ranks(data["curve"], data["ranking"], summary["curve"] == "COMPLETE")
    data["paired"] = table(root, files, "paired") if "paired.csv" in files else []
    check_pairs(data["curve"], data["paired"])
    data["transfer"] = table(root, files, "transfer") if "transfer.csv" in files else []
    if data["transfer"]:
        check_transfer(data["curve"], data["transfer"])
    data["requirements"] = table(root, files, "requirements") if "requirements.csv" in files else []
    if sum(int(r["tables"]) for r in data["inventory"]) != summary["tables"]:
        raise ValueError("inconsistent stage inventory")
    if sum(int(r["delivered"]) for r in data["attempts"]) != summary["tables"]:
        raise ValueError("missing attempt")
    return dict(summary=summary, **data)


def pace(timings):
    """Scale successful worker seconds by stage. Keep the smaller model fixed."""
    observed = [(r["stage"], int(r["tables"])) for r in timings]
    if observed == [("A", 981200), ("B", 16400), ("C", 2400)]:
        counts = (49057200, 822400, 120400)
    elif observed == [("A", 900000), ("B", 70000), ("C", 30000)]:
        counts = (45000000, 3500000, 1500000)
    else:
        return []
    output = []
    for row, planned in zip(timings, counts, strict=True):
        model, active, worker = (float(row[k]) for k in ("model_s", "active_s", "worker_s"))
        n, work, supply = int(row["tables"]), int(row["flops"]), float(row["capacity_tps"])
        if not (0 < model <= active <= worker < math.inf and work > 0 and 0 < supply < math.inf):
            raise ValueError("invalid performance clock")
        amount = planned / n * 0.00169196
        at_peak = 312e12 * n / work
        output.append(
            dict(
                stage=row["stage"],
                planned=planned,
                model_usd=amount * model,
                active_usd=amount * active,
                worker_usd=amount * worker,
                capacity=supply,
                demand_30=0.3 * at_peak,
                demand_50=0.5 * at_peak,
                supply_factor_30=0.3 * at_peak / supply,
            )
        )
    return output


def clocks(rows, *, rising=False, revised=False, partitioned=False, damped=False):
    """Compare frozen table budgets with the released per-update recipe."""
    output = {}
    for stage, control, reference, updates, heads in [
        ("A", 8e-4, 8e-4, 500000, [(654171, 20459), (327029, 10230)]),
        ("B", 1.25e-4, 1e-4, 40000, [(11070, 349), (5330, 171)]),
        ("C", 2.5e-5, 2e-5, 10000, [(1620, 102), (780, 50)]),
    ]:
        if rising:
            goals = {"A": (600030, 299970), "B": (47250, 22750), "C": (20250, 9750)}
            heads = [(n, n) for n in goals[stage]]
            control = reference
        output[stage] = {}
        for task, (goal, ticks) in zip(("classification", "regression"), heads, strict=True):
            warm = ticks / 100 if rising else max(1, round(ticks / 100))
            if revised and stage == "A" and task == "regression":
                control = 4e-4
                warm = ticks / 3 if partitioned else ticks * 0.08
            seen = steps = 0
            points = []
            for row in rows:
                if row["stage"] != stage or row["task"] != task:
                    continue
                seen += int(row["tables"])
                steps += int(row["steps"])
                tick = max(1, seen * ticks / goal)
                phase = (tick - warm) / (ticks - warm)
                expected = (
                    control * tick / warm
                    if tick <= warm
                    else 1e-7 + (control - 1e-7) * math.cos(phase * math.pi / 2) ** 2
                )
                if damped and stage == "A" and task == "regression":
                    norm = float(row["end_norm"])
                    if not 0 <= norm < math.inf:
                        raise ValueError("invalid end norm")
                    weight = min(1.0, max(0.0, (25 - 100 * seen / goal) / 15))
                    if norm * weight > 0.16:
                        expected *= (0.16 / (norm * weight)) ** 2
                actual = float(row["end_lr"])
                if (
                    not 0 < seen == int(row["applied"]) <= goal
                    or not 1 <= steps <= ticks
                    or not math.isclose(actual, expected, rel_tol=1e-10)
                ):
                    raise ValueError("inconsistent specialist clock")
                points.append((seen / goal, actual))
            output[stage][task] = dict(
                goal=goal,
                ticks=ticks,
                control_peak=control,
                reference_peak=reference,
                reference_updates=updates,
                warmup=warm / ticks,
                actual_updates=steps,
                applied=seen,
                points=points,
            )
    return output


def render(root):
    data = load(root)
    data["pace"] = pace(data["timings"])
    version = data["summary"].get("version")
    partitioned = version == "rising-million-v3"
    revised = partitioned or version == "rising-million-v2"
    damped = version == "rising-million-v4"
    rising = revised or damped or version == "rising-million-v1"
    data["clocks"] = clocks(
        data["training"], rising=rising, revised=revised, partitioned=partitioned, damped=damped
    )
    page = (HERE / "lesson.html.in").read_text()
    if rising:
        page = page.replace("The million-table rehearsal", "The rising curriculum")
        page = page.replace("The one-million-table rehearsal", "The rising curriculum")
        page = page.replace(
            "The rehearsal matched A and used 25% higher peaks in B and C. "
            "That difference cannot explain why progress slowed during A.",
            "This run uses all three released peaks. The curves coincide in relative time. "
            "The number and size of the actual optimizer updates still differ.",
        )
        if damped:
            page = page.replace(
                "This run uses all three released peaks. The curves coincide in relative time. "
                "The number and size of the actual optimizer updates still differ.",
                "The lines show scheduled learning rates. Dots show rates actually used "
                "at window ends. During the first quarter of A regression, a large raw "
                "gradient can reduce the Muon step after the safety check.",
            )
        if revised:
            page = page.replace(
                "The learning rate rises for roughly the first 1% of each specialist’s stage,",
                "The learning rate rises for 8% of stage A in regression and 1% otherwise,",
            ).replace(
                "This run uses all three released peaks. The curves coincide in relative time. "
                "The number and size of the actual optimizer updates still differ.",
                "After a safety stop, A regression uses a peak of 0.0004 with an 8% ramp. "
                "Other specialists and stages retain the released peaks and 1% ramp.",
            )
        if partitioned:
            page = page.replace(
                "8% of stage A in regression", "one third of stage A in regression"
            ).replace(
                "After a safety stop, A regression uses a peak of 0.0004 with an 8% ramp.",
                "After two safety stops, the regression rate rises to 0.0004 over 99,990 "
                "regression tables. Small initial microbatches give the optimizer more steps.",
            )
        page = page.replace(
            "The maximum retains these events.",
            "The learner bounds standardized regression queries at ±32. "
            "The unbounded targets remain in the tail statistics. "
            "Compare raw development errors when judging the two runs.",
        )
    for key, body in (
        ("__STYLES__", (HERE / "lesson.css").read_text()),
        (
            "__SCRIPT__",
            (HERE / "lesson.js")
            .read_text()
            .replace("/*STAGE_VIEW*/", (HERE / "stage_view.js").read_text()),
        ),
        ("__CLOCKS__", (HERE / "clocks.js").read_text()),
        ("__RESULTS__", inline(data)),
    ):
        if page.count(key) != 1:
            raise ValueError("unexpected template")
        page = page.replace(key, body)
    return page


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("measurements", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(render(args.measurements))
