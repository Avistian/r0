"""Pure functions over seed-atlas records and summaries: aggregation, diff and HTML.

Loaded by scripts/build_seed_atlas.py; it does no generation, git or file access.
"""

import html
import json
import math
from typing import Any

import numpy as np

METRICS = {
    "rows": "rows",
    "features": "features",
    "majority_class_share": "class balance (majority class share)",
    "mean_abs_feature_correlation": "mean |feature correlation|",
    "mean_abs_feature_target_correlation": "mean |feature-target correlation|",
    "target_variance": "target variance",
}
STATS = ("mean", "std", "min", "q25", "q50", "q75", "max")


def significant(value: float) -> float:
    return float(f"{value:.6g}")


def describe_values(values: list[float]) -> list[float | None] | None:
    if not values:
        return None
    v = np.asarray(values, dtype=np.float64)
    q25, q50, q75 = np.quantile(v, [0.25, 0.5, 0.75])
    std = float(v.std(ddof=1)) if len(v) > 1 else None
    stats = [float(v.mean()), std, float(v.min()), q25, q50, q75, float(v.max())]
    return [None if s is None else significant(float(s)) for s in stats]


def metric_values(records: list[dict[str, Any]], metric: str) -> list[float]:
    return [
        float(r["metrics"][metric])
        for r in records
        if r["metrics"] is not None and r["metrics"][metric] is not None
    ]


def group_summary(records: list[dict[str, Any]]) -> dict[str, Any]:
    ok = [r for r in records if r["status"] == "ok"]
    balances = [r["metrics"]["class_balance"] for r in ok if r["metrics"]["class_balance"]]
    return {
        "task_type": records[0]["task_type"],
        "family": records[0]["family"],
        "n_requested": len(records),
        "n_succeeded": len(ok),
        "n_failed": len(records) - len(ok),
        "n_refused": sum(r["status"] == "refused" for r in records),
        "metrics": {m: describe_values(metric_values(records, m)) for m in METRICS},
        "mean_class_balance": [significant(float(x)) for x in np.mean(balances, axis=0)]
        if balances
        else None,
    }


def groups(records: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    keyed: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for record in records:
        keyed.setdefault((record["task_type"], record["family"]), []).append(record)
    return list(keyed.values())


def render_summary(summary: dict[str, Any]) -> str:
    """Stable JSON with one line per family and task type, so diffs stay readable."""
    head = {k: v for k, v in summary.items() if k != "groups"}
    text = json.dumps(head, indent=1, sort_keys=True, allow_nan=False)
    lines = ",\n".join(
        "  " + json.dumps(group, sort_keys=True, allow_nan=False) for group in summary["groups"]
    )
    return text[:-2] + ',\n "groups": [\n' + lines + "\n ]\n}\n"


def compare(base: dict[str, Any] | None, source: str | None, summary: dict[str, Any]) -> dict:
    """Mean/std changes per matching family and task type; z uses both runs' standard errors."""
    if source is None:
        return {"status": "NOT_REQUESTED", "base": None, "groups": []}
    if base is None:
        return {"status": "NO_BASE_SUMMARY", "base": source, "groups": []}
    order = base["stats_order"]
    previous = {(g["task_type"], g["family"]): g for g in base["groups"]}
    rows: list[dict[str, Any]] = []
    for group in summary["groups"]:
        key = (group["task_type"], group["family"])
        old = previous.pop(key, None)
        entry: dict[str, Any] = {"task_type": key[0], "family": key[1], "metrics": {}}
        rows.append(entry)
        if old is None:
            entry["status"] = "NEW"
            continue
        entry["status"] = "COMPARED"
        entry["n_succeeded"] = [old["n_succeeded"], group["n_succeeded"]]
        for metric in METRICS:
            before, after = old["metrics"].get(metric), group["metrics"].get(metric)
            if before is None or after is None:
                continue
            change: dict[str, Any] = {}
            for stat in ("mean", "std"):
                a, b = before[order.index(stat)], after[STATS.index(stat)]
                if a is None or b is None:
                    continue
                change[stat] = {
                    "base": a,
                    "current": b,
                    "abs_change": significant(b - a),
                    "rel_change": significant((b - a) / abs(a)) if a else None,
                }
            sa, sb = before[order.index("std")], after[STATS.index("std")]
            if "mean" in change and sa is not None and sb is not None:
                se = math.sqrt(sa**2 / old["n_succeeded"] + sb**2 / group["n_succeeded"])
                delta = change["mean"]["current"] - change["mean"]["base"]
                change["mean"]["standard_error"] = significant(se)
                change["mean"]["z"] = significant(delta / se) if se else None
                change["mean"]["beyond_5_se"] = abs(delta) > 5 * se if se else delta != 0
            entry["metrics"][metric] = change
    rows += [{"task_type": t, "family": f, "status": "REMOVED", "metrics": {}} for t, f in previous]
    return {
        "status": "COMPARED",
        "base": source,
        "base_atlas_id": base.get("atlas_id"),
        "base_git_head": base.get("git_head"),
        "request_changed": base.get("request") != summary["request"],
        "groups": rows,
    }


def svg_histogram(values: list[float], width: int = 180, height: int = 56) -> str:
    if not values:
        return "<em>no values</em>"
    low, high = min(values), max(values)
    counts = [len(values)] if low == high else np.histogram(values, bins=12)[0].tolist()
    top = max(counts)
    bar = width / len(counts)
    bars = "".join(
        f'<rect x="{i * bar:.1f}" y="{height - 12 - c / top * (height - 14):.1f}" '
        f'width="{bar - 1:.1f}" height="{c / top * (height - 14):.1f}" fill="#4c78a8"/>'
        for i, c in enumerate(counts)
    )
    labels = (
        f'<text x="0" y="{height - 1}" font-size="9">{low:.3g}</text>'
        f'<text x="{width}" y="{height - 1}" font-size="9" text-anchor="end">{high:.3g}</text>'
    )
    return f'<svg width="{width}" height="{height}" role="img">{bars}{labels}</svg>'


def svg_scatter(points: list[tuple[float, float]], x_label: str, y_label: str) -> str:
    size, pad = 200, 28
    if not points:
        return "<em>no points</em>"
    xs, ys = [p[0] for p in points], [p[1] for p in points]

    def scale(v: float, lo: float, hi: float, span: float) -> float:
        return span / 2 if hi == lo else (v - lo) / (hi - lo) * span

    inner = size - 2 * pad
    dots = "".join(
        f'<circle cx="{pad + scale(x, min(xs), max(xs), inner):.1f}" '
        f'cy="{size - pad - scale(y, min(ys), max(ys), inner):.1f}" r="2.5" '
        'fill="#e45756" fill-opacity="0.7"/>'
        for x, y in points
    )
    axes = (
        f'<rect x="{pad}" y="{pad}" width="{inner}" height="{inner}" fill="none" stroke="#999"/>'
        f'<text x="{size / 2}" y="{size - 4}" font-size="9" text-anchor="middle">'
        f"{html.escape(x_label)} [{min(xs):.3g}, {max(xs):.3g}]</text>"
        f'<text x="10" y="{size / 2}" font-size="9" text-anchor="middle" '
        f'transform="rotate(-90 10 {size / 2})">'
        f"{html.escape(y_label)} [{min(ys):.3g}, {max(ys):.3g}]</text>"
    )
    return f'<svg width="{size}" height="{size}" role="img">{axes}{dots}</svg>'


def pairs(records: list[dict[str, Any]], x: str, y: str) -> list[tuple[float, float]]:
    return [
        (float(r["metrics"][x]), float(r["metrics"][y]))
        for r in records
        if r["metrics"] is not None and r["metrics"][x] is not None and r["metrics"][y] is not None
    ]


def table(header: list[str], rows: list[list[Any]]) -> str:
    head = "".join(f"<th>{html.escape(str(h))}</th>" for h in header)
    body = "".join(
        "<tr>" + "".join(f"<td>{html.escape(str(c))}</td>" for c in row) + "</tr>" for row in rows
    )
    return f"<table><tr>{head}</tr>{body}</table>"


def render_html(report: dict[str, Any], summary: dict[str, Any], diff: dict[str, Any]) -> str:
    esc = html.escape
    parts = [
        "<!doctype html><html><head><meta charset='utf-8'>",
        f"<title>{esc(summary['atlas_id'])}</title><style>",
        "body{font-family:sans-serif;margin:1.5em;max-width:1300px}",
        "table{border-collapse:collapse;margin:.5em 0}td,th{border:1px solid #ccc;",
        "padding:2px 6px;font-size:12px;text-align:right}th{background:#eee}",
        "pre{background:#f6f6f6;padding:.5em;font-size:12px}.grid{display:flex;flex-wrap:wrap;",
        "gap:10px}.cell{font-size:11px}</style></head><body>",
        f"<h1>Generator seed atlas {esc(summary['atlas_id'])}</h1>",
        f"<p>git HEAD <code>{esc(summary['git_head'])}</code>; wall time "
        f"{report['wall_seconds']:.1f} s; environment "
        f"{esc(json.dumps(summary['environment']))}</p>",
        "<h2>Frozen request</h2>",
        f"<pre>{esc(json.dumps(summary['request'], indent=1, sort_keys=True))}</pre>",
        f"<pre>{esc(json.dumps(summary['notes'], indent=1, sort_keys=True))}</pre>",
        "<h2>Counts</h2>",
        table(
            ["task type", "family", "N requested", "N succeeded", "N failed", "of which refused"],
            [
                [
                    g["task_type"],
                    g["family"],
                    g["n_requested"],
                    g["n_succeeded"],
                    g["n_failed"],
                    g["n_refused"],
                ]
                for g in summary["groups"]
            ],
        ),
        "<h2>Summary statistics</h2>",
    ]
    by_group = {(g[0]["task_type"], g[0]["family"]): g for g in groups(report["records"])}
    for group in summary["groups"]:
        key = (group["task_type"], group["family"])
        records = by_group[key]
        parts.append(f"<h3>{esc(key[0])} / {esc(key[1])}</h3>")
        rows = [
            [label, *("—" if s is None else s for s in (group["metrics"][m] or [None] * 7))]
            for m, label in METRICS.items()
        ]
        parts.append(table(["metric", *STATS], rows))
        if group["mean_class_balance"] is not None:
            parts.append(
                f"<p>mean class balance vector: {esc(str(group['mean_class_balance']))}</p>"
            )
        cells = [
            f"<div class='cell'>{esc(label)}<br>{svg_histogram(metric_values(records, m))}</div>"
            for m, label in METRICS.items()
        ]
        cells.append(
            "<div class='cell'>"
            + svg_scatter(
                pairs(records, "mean_abs_feature_target_correlation", "target_variance"),
                "mean |feature-target corr|",
                "target variance",
            )
            + "</div>"
        )
        if key[0] != "regression":
            cells.append(
                "<div class='cell'>"
                + svg_scatter(
                    pairs(records, "mean_abs_feature_correlation", "majority_class_share"),
                    "mean |feature corr|",
                    "majority class share",
                )
                + "</div>"
            )
        parts.append("<div class='grid'>" + "".join(cells) + "</div>")
    parts.append(
        "<p>Rows and features are fixed by the request, so the scatter plots use metrics that "
        "vary across seeds: target variance against mean |feature-target correlation|, and "
        "for classification, majority class share against mean |feature correlation|.</p>"
    )
    failures = [r for r in report["records"] if r["status"] != "ok"]
    parts.append(f"<h2>Failures ({len(failures)})</h2>")
    parts.append(
        table(
            ["task type", "family", "seed", "task_id", "status", "stage", "error"],
            [
                [
                    r["task_type"],
                    r["family"],
                    r["seed"],
                    r["task_id"],
                    r["status"],
                    r["stage"],
                    r["error"],
                ]
                for r in failures
            ],
        )
        if failures
        else "<p>None.</p>"
    )
    parts.append(f"<h2>Diff against base: {esc(diff['status'])}</h2>")
    if diff["status"] == "COMPARED":
        parts.append(
            f"<p>base {esc(str(diff['base']))} at {esc(str(diff['base_git_head']))}; "
            f"request changed: {diff['request_changed']}</p>"
        )
        rows = []
        for entry in diff["groups"]:
            if entry["status"] != "COMPARED":
                rows.append([entry["task_type"], entry["family"], entry["status"], "", "", "", ""])
            for metric, change in entry["metrics"].items():
                mean = change.get("mean", {})
                std = change.get("std", {})
                rows.append(
                    [
                        entry["task_type"],
                        entry["family"],
                        metric,
                        mean.get("abs_change", "—"),
                        mean.get("z", "—"),
                        std.get("abs_change", "—"),
                        "yes" if mean.get("beyond_5_se") else "",
                    ]
                )
        parts.append(
            table(["task type", "family", "metric", "Δ mean", "z", "Δ std", "beyond 5 SE"], rows)
        )
    elif diff["status"] == "NO_BASE_SUMMARY":
        parts.append(f"<p>No summary at {esc(str(diff['base']))}.</p>")
    parts.append("</body></html>\n")
    return "".join(parts)
