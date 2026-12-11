"""Self-contained HTML inspection, usable locally and in a notebook."""

import html
import json
from collections.abc import Sequence
from dataclasses import asdict

from r0.modules.episodes import PredictorView
from r0.modules.model.lib.contracts import Inspection, LearnerConfig


def inspection_html(result: Inspection, config: LearnerConfig) -> str:
    """Render actual values, masks and attention without loading external JavaScript."""

    view = result.view
    if not isinstance(view, PredictorView):
        raise TypeError("inspection display requires the scalar predictor view")

    def escaped(value: object) -> str:
        return html.escape(str(value))

    def table(headers: list[str], rows: Sequence[Sequence[object]]) -> str:
        return (
            "<table><tr>"
            + "".join(f"<th>{escaped(h)}</th>" for h in headers)
            + "</tr>"
            + "".join(
                "<tr>" + "".join(f"<td>{escaped(v)}</td>" for v in row) + "</tr>" for row in rows
            )
            + "</table>"
        )

    c, q, f, d = len(view.context), len(view.queries), len(view.features), config.cell_width
    stages = [
        ("Predictor view", f"C={c}, Q={q}, F={f}; context labels only"),
        ("Typed preprocessing", "Context statistics; missing / rare / unknown states"),
        ("Grouped cell embeddings", f"{c + q} × {f} × {d}; offsets 0,1,3 + early labels"),
        ("Column summaries", f"{f} × {config.inducing_states} × {d}; context keys only"),
        ("Within-row attention", f"{c + q} × ({f}+4) × {d}; four CLS tokens"),
        ("Row ICL", f"{c + q} × {4 * d}; context keys only + late labels"),
        ("Query head and decoding", f"{q} queries; declared classes or 19 quantiles"),
    ]
    diagram = (
        '<div class="flow">'
        + "".join(
            f'<div class="stage"><b>{escaped(title)}</b><br>{escaped(detail)}</div>'
            + ('<div class="arrow">↓</div>' if i < len(stages) - 1 else "")
            for i, (title, detail) in enumerate(stages)
        )
        + "</div>"
    )
    inputs = table(
        ["Split", "Row", *[feature.name for feature in view.features], "Context label"],
        [
            ["context", row.id, *row.values, view.context_targets[i]]
            for i, row in enumerate(view.context)
        ]
        + [["query", row.id, *row.values, "inaccessible"] for row in view.queries],
    )
    predictions = table(
        ["Query", *list(result.prediction.classes or ("median (original units)",))],
        [
            [identity, *values]
            for identity, values in zip(
                result.prediction.query_ids,
                result.prediction.values.detach().cpu().numpy().tolist(),
                strict=True,
            )
        ],
    )
    attention = (
        result.tensors[f"icl.{config.icl_blocks - 1}.weights"][0, c:]
        .detach()
        .cpu()
        .numpy()
        .tolist()
    )
    heatmap = (
        "<table><tr><th>Head 0</th>"
        + "".join(f"<th>{escaped(row.id)}</th>" for row in view.context)
        + "</tr>"
    )
    for row, weights in zip(view.queries, attention, strict=True):
        heatmap += (
            f"<tr><th>{escaped(row.id)}</th>"
            + "".join(
                f'<td style="background:rgba(35,130,180,{float(w):.4f})">{float(w):.5f}</td>'
                for w in weights
            )
            + "</tr>"
        )
    heatmap += "</table>"
    details = ""
    for key, tensor in result.tensors.items():
        details += f"<details><summary>{escaped(key)} {escaped(list(tensor.shape))}</summary>"
        details += (
            "<pre>"
            + escaped(json.dumps(tensor.detach().cpu().numpy().tolist(), indent=2))
            + "</pre></details>"
        )
    quantiles = ""
    if result.prediction.quantiles is not None:
        quantiles = "<h2>Quantiles in original units</h2>" + table(
            ["Level", *result.prediction.query_ids],
            [
                [level, *values]
                for level, values in zip(
                    result.prediction.levels,
                    result.prediction.quantiles.T.detach().cpu().numpy().tolist(),
                    strict=True,
                )
            ],
        )
    return (
        """<!doctype html><html lang="en"><meta charset="utf-8">
<title>r0 learner — one forward pass</title><style>
body{font:16px system-ui;background:#f5f7fb;color:#14243b;margin:0;padding:32px}
main{max-width:1100px;margin:auto}h1{font-size:36px}h2{margin-top:32px}
.flow{max-width:650px;margin:24px auto}.stage{background:white;border:1px solid #b9cddd;
border-left:5px solid #2382b4;border-radius:10px;padding:14px}
.arrow{text-align:center;color:#2382b4}
table{border-collapse:collapse;display:block;overflow:auto;background:white;margin:16px 0}
th,td{padding:10px;border:1px solid #cfdae6;text-align:left}th{background:#e8eff7}
pre{overflow:auto;max-height:350px;background:white;padding:16px}details{margin:8px 0}
.note{background:#fff0d9;padding:16px;border-radius:8px}
</style><main><h1>Follow one query through r0</h1>
<p class="note">Fixed random parameters; no training or predictive-quality claim.
This is the r0 TabICLv2-derived reference, not the published checkpoint.</p>"""
        + diagram
        + (
            "<h2>Observed inputs</h2>"
            + inputs
            + "<h2>Decoded predictions</h2>"
            + predictions
            + quantiles
            + "<h2>Query-to-context attention</h2><p>No query is a key or value.</p>"
            + heatmap
            + "<h2>Fitted preprocessing</h2><pre>"
            + escaped(json.dumps(result.preprocessing, indent=2))
            + "</pre><h2>Intermediate tensors and masks</h2>"
            + details
            + "<h2>Architecture configuration</h2><pre>"
            + escaped(json.dumps(asdict(config), indent=2))
            + "</pre></main></html>"
        )
    )
