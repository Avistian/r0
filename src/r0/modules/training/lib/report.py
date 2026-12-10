"""Standalone inspectable HTML and a downloadable bundle of training records."""

import html
import json
import zipfile
from pathlib import Path
from typing import Any

from r0.modules.training.lib.checkpoints import write_json


def write_report(out: Path, report: dict[str, Any]) -> None:
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "report.json", report)
    traces: list[dict[str, Any]] = []
    for path in sorted(out.rglob("trace.jsonl")):
        traces.extend(json.loads(line) for line in path.read_text().splitlines())
    steps = [row for row in traces if row.get("event") == "step"]
    panels: list[str] = []
    for key in ("loss", "gradient_norm", "parameter_delta"):
        values = [
            (sum(row["losses"].values()) / len(row["losses"]) if key == "loss" else row[key])
            for row in steps
        ]
        if values:
            lo, hi = min(values), max(values)
            points = " ".join(
                f"{20 + 760 * i / max(1, len(values) - 1):.2f},"
                f"{175 - 150 * (v - lo) / max(1e-12, hi - lo):.2f}"
                for i, v in enumerate(values)
            )
            panels.append(
                f"<h2>{key}</h2><p>{lo:.6g} to {hi:.6g}; execution order across attempts</p>"
                f'<svg viewBox="0 0 800 200" role="img" aria-label="{key} trace">'
                f'<polyline points="{points}" fill="none" stroke="#176b87" stroke-width="2"/></svg>'
            )
    payload = html.escape(json.dumps(report, indent=2, allow_nan=False))
    (out / "report.html").write_text(
        '<!doctype html><meta charset="utf-8"><title>r0 training evidence</title>'
        "<style>body{font:16px system-ui;max-width:1000px;margin:40px auto;padding:20px;"
        "background:#f8fafc;color:#17233a}"
        "pre{white-space:pre-wrap;background:white;padding:20px}svg{width:100%;background:white}</style>"
        f"<h1>Training evidence — {html.escape(str(report['status']))}</h1>"
        "<p>Inspect report.json and attempt traces for exact values, "
        "task IDs and recovery boundaries."
        " A mechanics pass is not learning acceptance.</p>"
        + "".join(panels)
        + f"<h2>Recorded result</h2><pre>{payload}</pre>"
    )
    with zipfile.ZipFile(out / "evidence.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(out.rglob("*")):
            if (
                path.is_file()
                and path.name != "evidence.zip"
                and "checkpoints" not in path.relative_to(out).parts
                and "wandb" not in path.relative_to(out).parts
            ):
                archive.write(path, path.relative_to(out))
