"""Finite denominator summaries and a preselected context-only 2-D gallery."""

import html
import json
from collections import Counter

import numpy as np


def distribution(values):
    finite = [float(v) for v in values if v is not None and np.isfinite(v)]
    return {
        "available": len(finite),
        "undefined": len(values) - len(finite),
        "values": finite,
        "quantiles": dict(
            zip(
                ("min", "p10", "median", "p90", "max"),
                np.quantile(finite, [0, 0.1, 0.5, 0.9, 1]).tolist(),
                strict=True,
            )
        )
        if finite
        else None,
    }


def summarize(rows, requested, gallery):
    summaries = {}
    for kind in ("regression", "binary", "multiclass"):
        relevant = [row for row in rows if row.get("task_type") == kind]
        key = "r2" if kind == "regression" else "auroc"
        summaries[kind] = {}
        for model in ("linear", "lightgbm"):
            entries = [
                row.get("models", {}).get(model, {"status": "unavailable"}) for row in relevant
            ]
            summaries[kind][model] = {
                "metric": key,
                "model_states": dict(Counter(entry["status"] for entry in entries)),
                **distribution(
                    [
                        entry.get(key) if entry["status"] == "available" else None
                        for entry in entries
                    ]
                ),
            }
    identities = [row["source_task_id"] for row in rows if row["status"] == "REPORTED"]
    return {
        "protocol": "offline-task-readiness-v1",
        "requested": requested,
        "reported": sum(row["status"] == "REPORTED" for row in rows),
        "pending": requested - len(rows),
        "failed": sum(row["status"] == "FAILED" for row in rows),
        "training_consumed": 0,
        "source_task_id_duplicates": len(identities) - len(set(identities)),
        "metrics": summaries,
        "descriptors": {
            key: distribution(
                [row["descriptors"][key] for row in rows if row["status"] == "REPORTED"]
            )
            for key in ("missing_fraction", "categorical_share", "largest_class_share")
        },
        "gallery": gallery,
        "selection_applied": False,
        "native_generator_correctness": "NOT_ASSESSED",
        "downstream_benefit": "NOT_MEASURED",
    }


def render_gallery(path, cards):
    sections = []
    for card in cards:
        title = html.escape(card["id"])
        if card["status"] != "AVAILABLE":
            sections.append(
                f"<section><h2>{title}</h2><p>{html.escape(card['reason'])}</p></section>"
            )
            continue
        x = np.asarray(card["inputs"], dtype=np.float64)
        y = np.asarray(card["targets"])
        keep = np.isfinite(x).all(axis=1)
        points, values = x[keep], y[keep]
        if len(points):
            low, high = points.min(axis=0), points.max(axis=0)
            coords = (points - low) / np.maximum(high - low, 1e-12)
            colors = (values - values.min()) / max(float(np.ptp(values)), 1e-12)
            circles = "".join(
                f'<circle cx="{20 + 260 * a:.2f}" cy="{280 - 260 * b:.2f}" r="2" '
                f'fill="rgb({int(255 * t)},70,{int(255 * (1 - t))})">'
                f"<title>x={px}, y={py}, target={v}</title></circle>"
                for (a, b), t, (px, py), v in zip(coords, colors, points, values, strict=True)
            )
        else:
            circles = ""
        sections.append(
            f'<section><h2>{title}</h2><svg viewBox="0 0 300 300">{circles}</svg>'
            f"<p>Context rows; {int((~keep).sum())} missing-coordinate rows "
            "not plotted.</p></section>"
        )
    path.write_text(
        '<!doctype html><meta charset="utf-8"><title>Preselected task gallery</title>'
        "<style>body{font:14px system-ui;margin:24px}main{display:grid;"
        "grid-template-columns:repeat(auto-fit,minmax(280px,1fr));gap:20px}"
        "section{border:1px solid #ddd;padding:12px}h2{font-size:15px}"
        "svg{width:100%;background:#fafafa}</style>"
        "<h1>Preselected 2-D context tasks</h1><p>Selection precedes loading/fitting. "
        "Failed or non-2-D slots remain visible. "
        "Axes and target colors scale per panel; hover points for exact values. "
        "No query labels appear.</p><main>" + "".join(sections) + "</main>"
    )
    path.with_suffix(".json").write_text(json.dumps(cards, indent=2, allow_nan=False) + "\n")
